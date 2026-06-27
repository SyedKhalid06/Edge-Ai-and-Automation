# -*- coding: utf-8 -*-
"""
assembler.py
Stitches the 6 Kling clips into one finished Instagram Reel:
trims each clip, adds stage-label captions, music, the CTA + logo
on the final shot, and exports a 9:16 MP4.

Uses ffmpeg (must be installed and on PATH).
"""
import os
import subprocess
import shutil


def _ffmpeg(args, label=""):
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"] + args
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({label}):\n{res.stderr[:400]}")


def check_ffmpeg():
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found. Install it and add to PATH.")


def _esc(text):
    """Escape text for ffmpeg drawtext."""
    return text.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\u2019")


def trim_clip(src, dest, seconds):
    """Trim a raw Kling clip to the target duration, normalise to 1080x1920."""
    vf = ("scale=1080:1920:force_original_aspect_ratio=increase,"
          "crop=1080:1920,setsar=1,fps=30")
    _ffmpeg(["-i", src, "-t", str(seconds), "-vf", vf,
             "-c:v", "libx264", "-preset", "medium", "-crf", "20",
             "-an", dest], label=f"trim {os.path.basename(src)}")


def add_caption(src, dest, text, color="white", at_bottom=True):
    """Burn a small stage label onto a clip."""
    y = "h-180" if at_bottom else "160"
    draw = (f"drawtext=text='{_esc(text)}':fontcolor={color}:fontsize=46:"
            f"box=1:boxcolor=black@0.45:boxborderw=18:"
            f"x=(w-text_w)/2:y={y}")
    _ffmpeg(["-i", src, "-vf", draw, "-c:v", "libx264", "-preset", "medium",
             "-crf", "20", "-an", dest], label="caption")


def add_cta_and_logo(src, dest, cta_text, logo_path=None, accent="#B8861B"):
    """Final shot: large CTA caption in the top third + optional logo.
    Font size auto-scales down for longer CTA text so it always fits 1080px wide."""
    n = len(cta_text)
    if n <= 22:
        fsize = 64
    elif n <= 32:
        fsize = 52
    elif n <= 42:
        fsize = 42
    else:
        fsize = 34
    # CTA text in the reserved top-third area, auto-sized to fit frame width
    cta = (f"drawtext=text='{_esc(cta_text)}':fontcolor=white:fontsize={fsize}:"
           f"box=1:boxcolor=black@0.5:boxborderw=20:"
           f"x=(w-text_w)/2:y=h*0.16")
    vf = cta
    inputs = ["-i", src]
    if logo_path and os.path.exists(logo_path):
        inputs += ["-i", logo_path]
        # scale logo to 280px wide, place it above the CTA
        filter_complex = (f"[1:v]scale=280:-1[lg];"
                           f"[0:v]{vf}[base];"
                           f"[base][lg]overlay=(W-w)/2:H*0.04")
        _ffmpeg(inputs + ["-filter_complex", filter_complex,
                          "-c:v", "libx264", "-preset", "medium", "-crf", "20",
                          "-an", dest], label="cta+logo")
    else:
        _ffmpeg(inputs + ["-vf", vf, "-c:v", "libx264", "-preset", "medium",
                          "-crf", "20", "-an", dest], label="cta")


def concat_clips(clip_paths, dest):
    """Concatenate the processed clips into one silent video."""
    list_file = dest + ".txt"
    with open(list_file, "w") as f:
        for c in clip_paths:
            f.write(f"file '{os.path.abspath(c)}'\n")
    _ffmpeg(["-f", "concat", "-safe", "0", "-i", list_file,
             "-c:v", "libx264", "-preset", "medium", "-crf", "20",
             "-an", dest], label="concat")
    os.remove(list_file)


def add_music(video, music, dest):
    """Mux a background track, trimmed to video length, with a soft fade."""
    if not music or not os.path.exists(music):
        shutil.copy(video, dest)
        return
    _ffmpeg(["-i", video, "-i", music,
             "-filter:a", "afade=t=in:st=0:d=1,afade=t=out:st=13:d=2,volume=0.8",
             "-c:v", "copy", "-c:a", "aac", "-shortest", dest], label="music")


def assemble(raw_clips, shots, cfg, work_dir, final_path):
    """
    Full assembly. raw_clips: list of 6 downloaded clip paths in shot order.
    Returns final_path.
    """
    check_ffmpeg()
    os.makedirs(work_dir, exist_ok=True)
    # per-shot durations (custom storyboards) or even split (default)
    durations = cfg.get("_shot_durations")
    if not durations:
        even = round(cfg["ad"]["length_seconds"] / len(shots), 2)
        durations = {s["id"]: even for s in shots}
    use_labels = cfg["branding"].get("stage_labels", True)
    accent = cfg["branding"].get("accent_color", "#B8861B")
    cta = cfg["message"]["cta_text"]
    photos_dir = cfg["_photos_dir"]
    logo_name = cfg["branding"].get("logo_file", "") or ""
    logo = os.path.join(photos_dir, logo_name) if logo_name.strip() else ""
    has_logo = bool(logo) and os.path.isfile(logo)

    last_id = shots[-1]["id"]
    processed = []
    for i, (raw, shot) in enumerate(zip(raw_clips, shots)):
        trimmed = os.path.join(work_dir, f"trim_{i+1}.mp4")
        per = durations.get(shot["id"], 2.5)
        trim_clip(raw, trimmed, per)
        final_clip = os.path.join(work_dir, f"clip_{i+1}.mp4")
        if shot["id"] == last_id:
            add_cta_and_logo(trimmed, final_clip, cta,
                             logo if has_logo else None, accent)
        elif use_labels:
            add_caption(trimmed, final_clip, shot["label"])
        else:
            shutil.copy(trimmed, final_clip)
        processed.append(final_clip)

    silent = os.path.join(work_dir, "_silent.mp4")
    concat_clips(processed, silent)

    music_file = cfg["branding"].get("music_file", "")
    music_path = os.path.join(photos_dir, music_file) if music_file else ""
    add_music(silent, music_path, final_path)
    return final_path
