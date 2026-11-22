# Experiments on CrisisMMD (public stand-in data)

CrisisMMD damage subset: 3,526 social-media photos from 7 disasters (QCRI, CC BY-NC-SA 4.0).
Binary label: damaged (severe + mild, 87%) vs not damaged (little or no damage, 13%).

Setup: frozen foundation model -> embedding -> logistic regression (class-balanced) with sigmoid
calibration. Thresholds: damaged >= 0.8, likely not damaged <= 0.2, review in between.
Evaluation: leave-one-event-out (train on 6 disasters, test on the 7th), plus a random 5-fold
split for comparison. Reproduce with `scripts/prepare_crisismmd.py`, then
`python -m damage_classifier.pipeline evaluate data/crisismmd <image_model>`.

## Foundation model comparison (2026-11-22)

| Model | Embedding size | Mean AUC, new event | AUC, random split | Auto "damaged" precision | To review |
|---|---|---|---|---|---|
| `facebook/dinov2-base` | 768 | 0.73 | 0.81 | 0.93 | 18% |
| `google/siglip2-base-patch16-224` | 768 | **0.81** | 0.85 | 0.95 | 20% |
| `openai/clip-vit-base-patch16` | 512 | **0.81** | 0.86 | 0.94 | 16% |

Embedding all 3,526 photos takes about 2 minutes per model on an Apple Silicon GPU.

## Findings

- SigLIP 2 and CLIP beat DINOv2 clearly on this data (+0.08 AUC on unseen events).
  A likely reason: they were trained on web images with captions, which resembles these
  social-media photos. Re-run the comparison on the Madagascar photos before choosing.
- A new disaster costs about 0.05-0.1 AUC compared with a random split, for every model.
- No photo scores below 0.2, so the "likely not damaged" band is empty. With 87% damaged in the
  training data, the calibrated scores lean towards damaged.
- Calibration breaks when the share of damaged photos differs per event (Hurricane Irma: 69%
  damaged, auto-"damaged" precision only 0.74-0.81). Calibrating on recent local data (the Kobo
  learning loop) is therefore essential.
- CrisisMMD is a weak proxy for Madagascar: mixed social-media photos (aerial, news, text),
  crowd-sourced labels, few undamaged examples.

## Label quality (contact sheets, 20 random photos per class)

`scripts/contact_sheet.py data/crisismmd severity`

- **little_or_no_damage** contains clear damage (debris fields, destroyed beach houses, trees on
  houses, flooded streets) and photos without any building (fire truck, cattle, helicopter,
  orange sky). Roughly a third of the sample looks mislabelled for a house-damage task.
- **mild_damage** contains collapsed buildings and a sinkhole, plus news screenshots (Guardian,
  Al Jazeera logos), a map screenshot and posed group photos.
- **severe_damage** is dominated by dramatic scenes: wildfires, floods, aerial views. Very few
  photos show one house.
- So the model can learn "dramatic disaster scene" rather than "damaged house". This, not the
  method, likely limits the scores above.

## Duplicates (perceptual hash, <= 4 differing bits)

- 320 pairs of (nearly) identical photos, involving 414 photos (12%); mostly retweets.
- 64 pairs have a different severity label, 10 even a different binary label: direct evidence of
  label noise.
- 13 pairs cross events; the rest sit within one event, which flatters the random-split scores.

## Quality check (`scripts/quality_report.py`)

Default limits flag 9% of photos: 236 low resolution (< 300 px short side), 43 blurry,
21 too dark, 13 low contrast, 4 too bright.

- First version enlarged small photos before measuring blur, so the "worst blur" photos were
  really low-resolution ones. Fixed: photos are only shrunk, never enlarged.
- After the fix, the worst blur photos are genuinely unsharp (smoke, rain, fog, motion, night).
- "Too dark" catches night photos, and also screenshots with black bars.
- Limits to be re-tuned on Madagascar photos (Kobo large JPEGs, 1280 px).
