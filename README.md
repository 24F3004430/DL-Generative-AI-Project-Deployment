---
title: Steel Surface Defect Detection
emoji: 🔩
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 5.9.1
app_file: app.py
pinned: false
license: mit
short_description: Segmentation of 4 steel-strip defect types (IITM BSDA2001P)
---

# Industrial Surface Defect Detection

**Akshara Valanju · Student ID 24f3004430** · Introduction to DL and GenAI (BSDA2001P), Kaggle competition T3 2026.

Upload a 128×800 grayscale steel-strip image. An ensemble of pretrained CNN segmenters
(U-Net / FPN, EfficientNet-B3 / ResNet-34, 1.5× input) predicts masks for `defect_a` to
`defect_d`, applies 4-way flip test-time augmentation and tuned post-processing
(thresholds, minimum areas, presence gates), and shows the overlay, per-class presence
probability, mask area and run-length-encoded masks.

- Public leaderboard score: 0.7109 (final run), 0.716 (best submission)

## Run locally

```bash
pip install -r requirements.txt gradio
python package_weights.py --project 24f3004430-iit-madras-foundation/24f3004430-t32026 --models probe_x15 --folds 0 1 2 3
python app.py        # http://localhost:7860
```

## Deploy to a Hugging Face Space

Weights are not stored in Git; they come from Weights & Biases (`package_weights.py`).
Full steps: [`DEPLOY_STEPS.md`](DEPLOY_STEPS.md). Short version: create a Gradio / Blank
Space, upload `app.py`, `requirements.txt`, `README.md` and the `models/` folder to its root.

