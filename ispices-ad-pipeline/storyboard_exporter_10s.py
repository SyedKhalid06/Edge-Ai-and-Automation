# -*- coding: utf-8 -*-
"""
storyboard_exporter_10s.py
Custom 4-shot storyboard for the 10-second exporter-targeted ad.
Concept: "One Rejected Container" - a hook-driven B2B ad.

Structure (10s total):
  Shot 1  HOOK     0.0-3.0s  the pain: a rejected, inconsistent cardamom lot
  Shot 2  TURN     3.0-6.0s  the iSpices answer: machine grading & sorting
  Shot 3  PROOF    6.0-8.0s  hand-picked uniform premium pods
  Shot 4  CLOSE    8.0-10.0s hero shot, clean top third for logo + CTA

This module is plugged in by run_pipeline.py when
config.yaml has  ad: storyboard: "exporter_10s"
"""

STYLE_BLOCKS = {
    "cinematic realism":
        "photorealistic, cinematic realism, warm documentary colour grade, "
        "soft natural lighting, shallow depth of field, ultra detailed, high resolution",
    "stylized vibrant":
        "stylized, vibrant heightened colours, glossy modern look, bold and crisp, "
        "high contrast, ultra detailed, high resolution",
    "warm earthy artisanal":
        "warm earthy artisanal look, soft natural light, green and gold palette, "
        "handcrafted feel, gentle film grain, ultra detailed, high resolution",
}

NEGATIVE = ("text, letters, words, captions, watermark, logo, distorted, deformed, "
            "extra fingers, blurry, low quality, oversaturated, cartoonish, glitchy")

# how long each shot occupies in the final 10s cut
SHOT_SECONDS = {1: 3.0, 2: 3.0, 3: 2.0, 4: 2.0}


def _style(cfg):
    return STYLE_BLOCKS.get(cfg["ad"]["style"].lower().strip(),
                            STYLE_BLOCKS["cinematic realism"])


def build_storyboard(cfg):
    """Return the 4-shot exporter storyboard."""
    p = cfg["product"]["name"]
    gp = p if p.lower().startswith(("green", "black", "white")) else f"green {p}"
    origin = cfg["product"]["origin"]
    style = _style(cfg)
    ar = cfg["ad"]["aspect_ratio"]
    tail = f"{style}, {ar} vertical aspect ratio, no text, no logo, no watermark"

    shots = [
        {
            # ---- HOOK: the importer's nightmare ----
            "id": 1, "name": "Hook", "label": "",
            "photo_key": "farm",   # unused (no photos) - kept for pipeline compatibility
            "motion": (
                f"Cinematic close-up of a disappointing batch of low-grade {gp} pods - "
                f"dull, shrivelled, uneven, mixed pale and brownish pods scattered on a "
                f"plain surface, a hand pushing the poor batch away in rejection. Cold "
                f"flat lighting, slightly desaturated, a sense of loss and frustration. "
                f"The shot then begins to pull back. {tail}."),
            "start_frame": (
                f"A cinematic close-up of a poor low-grade batch of {gp} pods, dull and "
                f"uneven, pale and brownish mixed pods on a plain cold-lit surface, a "
                f"human hand entering frame to push them away. Desaturated, flat light, "
                f"sense of rejection. {tail}."),
            "end_frame": (
                f"A cinematic wider shot of the rejected dull {gp} pods being swept aside, "
                f"the frame darkening at the edges, cold flat light. {tail}."),
        },
        {
            # ---- TURN: the iSpices answer ----
            "id": 2, "name": "Turn", "label": "",
            "photo_key": "grading",
            "motion": (
                f"A dramatic shift to warm bright light: vivid uniform {gp} pods flowing "
                f"in a smooth stream through a gleaming stainless steel grading and "
                f"colour-sorting machine, perfectly matched bright green pods cascading, "
                f"clean modern facility, energetic precise motion, sense of control and "
                f"quality. {tail}, no people."),
            "start_frame": (
                f"A cinematic shot of vivid bright green {gp} pods beginning to flow into "
                f"a gleaming stainless steel grading machine, warm bright light, clean "
                f"modern facility, polished metal. {tail}, no people."),
            "end_frame": (
                f"A cinematic shot of a smooth cascading stream of perfectly uniform "
                f"bright vivid {gp} pods leaving the colour-sorting machine, glossy and "
                f"premium, warm bright light. {tail}, no people."),
        },
        {
            # ---- PROOF: the human quality check ----
            "id": 3, "name": "Proof", "label": "",
            "photo_key": "handpicking",
            "motion": (
                f"Cinematic close-up of clean human hands gently lifting a handful of "
                f"flawless, plump, vivid green hand-picked {gp} pods, examining their "
                f"premium quality, warm soft light, intimate and reassuring, slow graceful "
                f"motion, natural realistic hands with correct five fingers. {tail}."),
            "start_frame": (
                f"A cinematic close-up of clean human hands above a tray of premium {gp} "
                f"pods, fingers reaching to select the best, warm soft light, natural "
                f"realistic hands with correct five fingers. {tail}."),
            "end_frame": (
                f"A cinematic close-up of human fingers holding a handful of flawless "
                f"plump vivid green {gp} pods in sharp focus, warm soft light, natural "
                f"realistic hands with correct five fingers. {tail}."),
        },
        {
            # ---- CLOSE: hero + CTA space ----
            "id": 4, "name": "Close", "label": cfg["message"]["cta_text"],
            "photo_key": "hero",
            "motion": (
                f"Cinematic hero shot of a generous pile of premium hand-picked {gp} pods "
                f"in a rustic wooden bowl on a dark elegant surface, a few loose pods "
                f"around it, soft warm spotlight from above, deep rich shadows, faint "
                f"aroma haze, the top third of the frame clean dark and empty, very slow "
                f"subtle push-in. {tail}, no people."),
            "start_frame": (
                f"A cinematic hero shot of premium {gp} pods in a rustic wooden bowl on a "
                f"dark elegant surface, soft warm spotlight, deep shadows, the top third "
                f"of the frame clean dark and empty. {tail}, no people."),
            "end_frame": (
                f"The same cinematic hero shot of premium {gp} pods in a rustic wooden "
                f"bowl, framed slightly closer, warm spotlight, deep shadows, faint aroma "
                f"haze, the top third of the frame clean dark and empty for logo "
                f"placement. {tail}, no people."),
        },
    ]
    for s in shots:
        s["negative"] = NEGATIVE
    return shots


def shot_seconds(shot_id):
    """Final-cut duration for a given shot id."""
    return SHOT_SECONDS.get(shot_id, 2.5)


if __name__ == "__main__":
    demo = {
        "product": {"name": "Green Cardamom", "origin": "Kerala, India", "brand": "iSpices"},
        "ad": {"length_seconds": 10, "style": "cinematic realism", "aspect_ratio": "9:16"},
        "message": {"cta_text": "iSpices - DM us for samples & live pricing"},
    }
    sb = build_storyboard(demo)
    total = sum(shot_seconds(s["id"]) for s in sb)
    print(f"Exporter 10s storyboard: {len(sb)} shots, total {total}s\n")
    for s in sb:
        print(f"[{shot_seconds(s['id'])}s] Shot {s['id']} - {s['name']}")
        print("  ", s["motion"][:110], "...\n")
