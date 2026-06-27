# -*- coding: utf-8 -*-
"""
prompt_builder.py
Turns the config into the 6-shot storyboard: motion prompts, start/end
frame prompts and negative prompts. No manual prompt writing needed.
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


def _style(cfg):
    return STYLE_BLOCKS.get(cfg["ad"]["style"].lower().strip(),
                            STYLE_BLOCKS["cinematic realism"])


def build_storyboard(cfg):
    """Return a list of 6 shot dicts, each fully specified."""
    p = cfg["product"]["name"]
    origin = cfg["product"]["origin"]
    # avoid awkward doubling like "green Green Cardamom"
    gp = p if p.lower().startswith(("green", "black", "white")) else f"green {p}"
    style = _style(cfg)
    ar = cfg["ad"]["aspect_ratio"]
    tail = f"{style}, {ar} vertical aspect ratio, no text, no logo, no watermark"

    shots = [
        {
            "id": 1, "name": "Farm", "label": "From the Farm",
            "photo_key": "farm",
            "motion": (f"Cinematic aerial shot slowly descending over a lush {gp} "
                       f"plantation in the misty hills of {origin}, broad green leaves, "
                       f"golden sunrise light breaking through light mist, dewdrops "
                       f"glistening, gentle camera descent. {tail}, no people."),
            "start_frame": (f"A sweeping wide aerial view of a lush {gp} plantation "
                            f"in the misty hills of {origin} at golden sunrise, rolling "
                            f"rows of tall plants, soft low mist, warm sun rays. {tail}, "
                            f"no people."),
            "end_frame": (f"A closer low aerial view descending toward the {gp} plants, "
                          f"broad green leaves filling the frame, small green pods at the "
                          f"stalk base, dewdrops in golden light. {tail}, no people."),
        },
        {
            "id": 2, "name": "Drier", "label": "Sun-Dried",
            "photo_key": "drier",
            "motion": (f"Cinematic close-up of fresh {gp} pods on a traditional "
                       f"drying tray in a warm drying facility, soft warm air shimmer "
                       f"rising, golden light, faint steam, slow lateral camera slide. "
                       f"{tail}."),
            "start_frame": (f"A cinematic close-up of bright fresh {gp} pods spread "
                            f"evenly on a traditional woven drying tray, warm amber light, "
                            f"faint warm-air haze, plump vivid pods. {tail}."),
            "end_frame": (f"A cinematic close-up of the same {gp} pods on the drying tray, "
                          f"now slightly deeper in colour and drier, gentle warm-air "
                          f"shimmer, soft golden glow, rich pod texture. {tail}."),
        },
        {
            "id": 3, "name": "Grading", "label": "Machine-Graded",
            "photo_key": "grading",
            "motion": (f"Cinematic close-up of dried {gp} pods flowing through a "
                       f"gleaming stainless steel grading machine, pods cascading down a "
                       f"vibrating sorting chute and being sized, clean modern facility, "
                       f"soft industrial light with warm highlights, camera tracks the "
                       f"flow. {tail}, no people."),
            "start_frame": (f"A cinematic close-up of dried {gp} pods at the top of a "
                            f"gleaming stainless steel grading machine, pods starting to "
                            f"flow onto a chute, clean modern facility, polished metal. "
                            f"{tail}, no people."),
            "end_frame": (f"A cinematic close-up of {gp} pods sized and separated "
                          f"into even streams on the stainless steel grading chute, "
                          f"gleaming surfaces, sense of precision. {tail}, no people."),
        },
        {
            "id": 4, "name": "Sorting", "label": "Colour-Sorted",
            "photo_key": "sorting",
            "motion": (f"Cinematic macro shot of vivid {gp} pods cascading through a "
                       f"colour-sorting machine, uniform bright green pods separated from "
                       f"off-colour ones, clean modern facility, glossy pods catching the "
                       f"light, smooth dynamic motion. {tail}, no people."),
            "start_frame": (f"A cinematic macro shot of {gp} pods entering a colour-"
                            f"sorting machine, a flowing stream of slightly varied green "
                            f"shades, clean modern facility, glossy pods. {tail}, no people."),
            "end_frame": (f"A cinematic macro shot of a cascading stream of perfectly "
                          f"uniform bright vivid {gp} pods, all matched in colour and "
                          f"size, glossy and premium, soft glowing light. {tail}, no people."),
        },
        {
            "id": 5, "name": "Handpicking", "label": "Hand-Picked",
            "photo_key": "handpicking",
            "motion": (f"Cinematic close-up of clean human hands gently sorting a tray of "
                       f"premium {gp} pods, fingers selecting the finest plumpest "
                       f"pods, warm soft natural light, intimate and tactile, slow "
                       f"graceful motion, natural realistic hands with correct fingers. "
                       f"{tail}."),
            "start_frame": (f"A cinematic close-up of clean human hands hovering over a "
                            f"tray of premium {gp} pods, fingers about to select, "
                            f"warm soft light, rich green pods, natural realistic hands "
                            f"with correct five fingers. {tail}."),
            "end_frame": (f"A cinematic close-up of human fingers holding a small handful "
                          f"of the finest plumpest vivid {gp} pods, warm soft light, "
                          f"chosen pods in sharp focus, natural realistic hands with "
                          f"correct five fingers. {tail}."),
        },
        {
            "id": 6, "name": "Hero", "label": cfg["message"]["cta_text"],
            "photo_key": "hero",
            "motion": (f"Cinematic hero shot of a generous pile of premium hand-picked "
                       f"{gp} pods in a rustic wooden bowl on a dark elegant surface, "
                       f"a few loose pods around it, soft warm spotlight from above, deep "
                       f"shadows, faint aroma haze, the top third of the frame clean dark "
                       f"empty background, very slow subtle push-in. {tail}, no people."),
            "start_frame": (f"A cinematic hero shot of premium {gp} pods in a rustic "
                            f"wooden bowl on a dark elegant surface, loose pods scattered, "
                            f"soft warm spotlight, deep shadows, the top third of the "
                            f"frame clean dark and empty. {tail}, no people."),
            "end_frame": (f"The same cinematic hero shot of premium {gp} pods in a "
                          f"rustic wooden bowl, framed slightly closer, warm spotlight, "
                          f"deep shadows, faint aroma haze, the top third of the frame "
                          f"clean dark and empty for logo placement. {tail}, no people."),
        },
    ]
    for s in shots:
        s["negative"] = NEGATIVE
    return shots


def shot_duration(cfg):
    """Seconds each shot occupies in the final edit."""
    return round(cfg["ad"]["length_seconds"] / 6.0, 2)


if __name__ == "__main__":
    demo = {
        "product": {"name": "Green Cardamom", "origin": "Kerala, India", "brand": "iSpices"},
        "ad": {"length_seconds": 15, "style": "cinematic realism", "aspect_ratio": "9:16"},
        "message": {"cta_text": "DM us for samples & live pricing",
                    "target_market": "Gulf importers"},
    }
    sb = build_storyboard(demo)
    print(f"Built {len(sb)} shots, {shot_duration(demo)}s each\n")
    for s in sb:
        print(f"--- Shot {s['id']}: {s['name']} ---")
        print("MOTION:", s["motion"][:120], "...\n")
