# iSpices Ad Video Pipeline

A **fully automated Instagram ad-video generator** for the iSpices cardamom export brand. Edit one config file, run one command, and get a finished 9:16 Reel — no manual prompt-writing and no video editing.

## What it does

From a single `config.yaml` the pipeline:

1. **Builds the storyboard** — a 6-shot product story (Farm → Sun-Dried → Machine-Graded → Colour-Sorted → Hand-Picked → Hero/CTA), or a 4-shot 10-second B2B "exporter hook" ad.
2. **Auto-writes every prompt** — motion, start-frame, end-frame, and negative prompts per shot, styled by your chosen look (cinematic realism / stylized vibrant / warm earthy artisanal). No manual prompt engineering.
3. **Generates each shot via the Kling AI video API** — image-to-video when you supply a real facility photo, otherwise text-to-video. Handles JWT auth and job polling.
4. **Assembles the final Reel with ffmpeg** — trims clips, burns stage-label captions, overlays the CTA + logo on the hero shot, adds a music track with fades, and exports a 1080×1920 MP4.

## Files

| File | Role |
|------|------|
| `run_pipeline.py` | Main runner — orchestrates storyboard → Kling → assembly. |
| `prompt_builder.py` | Default 6-shot storyboard + automatic prompt generation. |
| `storyboard_exporter_10s.py` | Alternative 4-shot, 10s hook-driven B2B storyboard. |
| `kling_client.py` | Minimal Kling AI video API client (JWT auth, submit, poll, download). |
| `assembler.py` | ffmpeg edit: trim, captions, CTA + logo, music, concat. |
| `config.example.yaml` | Copy to `config.yaml` and fill in your product, photos, and Kling keys. |

## Setup

```bash
pip install -r requirements.txt        # pyyaml, pyjwt
# also install ffmpeg and ensure it's on your PATH
```

1. Copy the example config and edit it:
   ```bash
   cp config.example.yaml config.yaml
   ```
   Set your product, CTA, style, and your **Kling API access/secret keys**.
   (`config.yaml` is gitignored, so your keys never get committed.)
2. Put your facility photos, logo, and music in `input_photos/` (filenames must match the config).
3. Run it:
   ```bash
   python run_pipeline.py
   ```
4. Find your finished ad at `output/iSpices_ad.mp4`.

## Notes

- A **Kling AI** account with API access is required for full automation. Get keys from the Developer/API section of the Kling console.
- **ffmpeg** does the editing — it must be installed separately (it's not a pip package).
- Completed shots are cached in `output/_work/`, so if a later shot fails you can re-run without regenerating everything.
