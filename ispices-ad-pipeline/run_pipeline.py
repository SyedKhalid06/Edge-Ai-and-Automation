# -*- coding: utf-8 -*-
"""
run_pipeline.py
=================================================
iSpices Ad Video Pipeline  -  main runner.

WHAT IT DOES (fully automated):
  1. Reads your inputs from config.yaml
  2. Builds the 6-shot storyboard + all prompts automatically
  3. Calls the Kling API to generate each shot
     (image-to-video if you supplied a facility photo, else text-to-video)
  4. Downloads every clip
  5. Assembles them with captions, music, CTA + logo into a finished MP4

USAGE:
  1. Edit config.yaml  (product, length, CTA, photos, Kling keys)
  2. Put facility photos + logo + music in  input_photos/
  3. Run:   python run_pipeline.py
  4. Find your video in  output/

REQUIREMENTS:
  pip install pyyaml pyjwt
  ffmpeg installed and on PATH
=================================================
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

try:
    import yaml
except ImportError:
    sys.exit("Missing dependency. Run:  pip install pyyaml pyjwt")

import prompt_builder
from kling_client import KlingClient, KlingError, download
import assembler


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def get_storyboard_module(cfg):
    """Pick the storyboard module. Default = even 6-shot; or a named custom one."""
    name = (cfg.get("ad") or {}).get("storyboard", "").strip()
    if name == "exporter_10s":
        import storyboard_exporter_10s as mod
        return mod
    return prompt_builder  # default 6-shot builder


def load_config():
    path = os.path.join(HERE, "config.yaml")
    if not os.path.exists(path):
        sys.exit("config.yaml not found next to run_pipeline.py")
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_photos_dir"] = os.path.join(HERE, "input_photos")
    return cfg


def photo_path(cfg, key):
    """Return the full path to a facility photo, or None if not provided/missing."""
    fname = (cfg.get("photos") or {}).get(key, "")
    if not fname:
        return None
    full = os.path.join(cfg["_photos_dir"], fname)
    return full if os.path.exists(full) else None


def main():
    print("=" * 60)
    print("  iSpices Ad Video Pipeline")
    print("=" * 60)
    cfg = load_config()

    product = cfg["product"]["name"]
    length = cfg["ad"]["length_seconds"]
    log(f"Product: {product}  |  Length: {length}s  |  Style: {cfg['ad']['style']}")

    # ---- 1. Storyboard ----
    sb_mod = get_storyboard_module(cfg)
    shots = sb_mod.build_storyboard(cfg)
    # per-shot durations: custom storyboards expose shot_seconds(); default splits evenly
    if hasattr(sb_mod, "shot_seconds"):
        durations = {s["id"]: sb_mod.shot_seconds(s["id"]) for s in shots}
    else:
        even = round(cfg["ad"]["length_seconds"] / len(shots), 2)
        durations = {s["id"]: even for s in shots}
    cfg["_shot_durations"] = durations
    log(f"Storyboard built: {len(shots)} shots, total "
        f"{round(sum(durations.values()),1)}s")

    # ---- 2. Kling client ----
    try:
        client = KlingClient(
            cfg["kling"]["access_key"], cfg["kling"]["secret_key"],
            model=cfg["kling"].get("model", "kling-v1-6"),
            mode=cfg["kling"].get("mode", "pro"))
    except KlingError as e:
        sys.exit(f"\nKling setup error: {e}\n"
                 f"Add your Kling API keys to config.yaml, then re-run.")

    clip_secs = cfg["kling"].get("clip_seconds", 5)
    ar = cfg["ad"]["aspect_ratio"]
    work_dir = os.path.join(HERE, cfg["output"]["folder"], "_work")
    os.makedirs(work_dir, exist_ok=True)

    # ---- 3. Generate each shot ----
    raw_clips = []
    for shot in shots:
        sid = shot["id"]
        img = photo_path(cfg, shot["photo_key"])
        mode = "image-to-video" if img else "text-to-video"
        log(f"Shot {sid} ({shot['name']}): submitting [{mode}] ...")
        try:
            task_id, endpoint = client.submit_shot(
                prompt=shot["motion"], negative=shot["negative"],
                image_path=img, duration=clip_secs, aspect_ratio=ar)
            log(f"Shot {sid}: task {task_id} submitted, waiting for render ...")
            url = client.wait_for(task_id, endpoint)
            dest = os.path.join(work_dir, f"raw_{sid}.mp4")
            download(url, dest)
            raw_clips.append(dest)
            log(f"Shot {sid}: clip downloaded OK")
        except KlingError as e:
            sys.exit(f"\nShot {sid} failed: {e}\n"
                     f"Fix the issue and re-run (completed shots are cached in _work).")

    # ---- 4. Assemble ----
    log("All 6 clips ready. Assembling final video ...")
    out_dir = os.path.join(HERE, cfg["output"]["folder"])
    os.makedirs(out_dir, exist_ok=True)
    final_path = os.path.join(out_dir, cfg["output"]["filename"] + ".mp4")
    try:
        assembler.assemble(raw_clips, shots, cfg, work_dir, final_path)
    except RuntimeError as e:
        sys.exit(f"\nAssembly error: {e}")

    print("\n" + "=" * 60)
    log(f"DONE  ->  {final_path}")
    print("  Your Instagram ad is ready to post.")
    print("=" * 60)


if __name__ == "__main__":
    main()
