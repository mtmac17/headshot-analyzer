# Headshot Analyzer

Ranks a folder of headshots using local AI — no photos are uploaded or sent anywhere.

Built for people who've just come back from a photography session with 100+ shots and need to pick a top 3.

## How it works

MediaPipe Face Mesh detects 478 facial landmarks per photo. Four viewer-impact metrics are scored:

| Metric | Weight | What it measures |
|---|---|---|
| **Smile & Warmth** | 36% | Corner lift, mouth width expansion, teeth showing, Duchenne eye squint |
| **Eye Contact** | 28% | Eye openness (EAR) + iris position relative to eye centre |
| **Pose & Confidence** | 16% | Yaw / pitch / roll — how directly you're facing the camera |
| **Natural Expression** | 10% | Brow relaxedness, lip tension |
| **Sharpness** | 5% | Laplacian variance of the face region — focus quality |
| **Exposure** | 5% | Face brightness vs ideal midtone — under/over-exposed faces penalised |

Scores are normalised within your photo set — 100 = best of your batch, 0 = worst. Thumbnails are cropped to the face region.

## Setup

Requires Python 3.9–3.11. MediaPipe does not currently support Python 3.12+.

```bash
pip install -r requirements.txt
```

## Usage

```bash
python analyze.py "C:\path\to\your\photos"
```

Supports `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`, `.tiff`.

A self-contained `results.html` is generated and opened automatically in your browser. All thumbnails are embedded — no server needed.

## Gallery features

- **Sort** by overall score or any individual metric
- **★ Shortlist** — click the star on any card to save candidates; filter to "Shortlisted" to compare finalists. Saved in browser localStorage across refreshes.
- **Side-by-side compare** — click "Add to compare" on 2–3 cards, then "Open side by side" in the floating bar. Full-size images with metric bars under each.
- **Glasses filter** — click "Has glasses" on photos with glasses to tag them, then filter to "Glasses only". Tags persist in localStorage.

## Notes

- **Everything runs locally.** No pixels leave your machine. MediaPipe runs inference on-device.
- Sharpness and exposure are scored on the face region only (not the background), so bokeh and studio lighting don't distort the results. If your photos are from a single session with consistent lighting, these metrics will cluster near the same value and have minimal effect on ranking.
- The glasses filter is manual. Automatic glasses detection via edge analysis proved unreliable across different frame styles and lighting; one click per photo is more accurate.
- Scores are relative to your specific photo set, not an absolute scale.

## Requirements

- `opencv-python` — image loading, head pose estimation
- `mediapipe==0.10.9` — face landmark detection (version-pinned; newer versions changed the API)
- `Pillow` — thumbnail generation
- `numpy` — numerical operations

## License

MIT
