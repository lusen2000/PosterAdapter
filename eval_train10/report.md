# Poster Adaptation Scoring Report (reference = 100)

The official reference image (`hk_retail_60_png`) is treated as the ground truth: compared with itself every metric is 1.0 and the total score is 100.0. The deterministic route (`gen_expert` outputs) and the generative route (`Seedream`) are scored against the same reference with the same formula; the score measures similarity to the reference, not absolute design quality.

## Scoring method

| Metric | Weight | What it measures | Implementation |
| --- | --- | --- | --- |
| `dino_cls` DINOv2 CLS cosine | 0.30 | semantics / subject / overall look | cosine of DINOv2 ViT-S/14 CLS embeddings |
| `dino_patch` DINOv2 patch cosine | 0.15 | layout / regional placement | mean cosine of DINOv2 16x16 patch tokens |
| `text_f1` OCR char F1 | 0.22 | copy accuracy and completeness | RapidOCR normalised character-multiset F1 |
| `text_line` OCR line similarity | 0.13 | line-level copy structure | length-weighted OCR line edit similarity (best match in candidate) |
| `palette` Palette histogram | 0.08 | brand colours | RGB 4x4x4 histogram intersection |
| `ssim` Low-res SSIM | 0.12 | low-level composition (light/dark blocks) | SSIM on 96x96 grayscale thumbnails |

Total score = 100 x sum(weight x metric). Every metric equals 1.0 on identical images (reference self-check = 100.0).

## Overview

| Route | Samples | Total | DINOv2 CLS cosine x100 | DINOv2 patch cosine x100 | OCR char F1 x100 | OCR line similarity x100 | Palette histogram x100 | Low-res SSIM x100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Reference (self-check, 100 baseline) | 1 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| Deterministic route (Expert adapter) | 70 | 60.7 | 71.1 | 44.2 | 69.7 | 65.2 | 70.4 | 27.7 |
| Generative route (Seedream) | 70 | 73.2 | 82.7 | 52.7 | 87.4 | 86.8 | 86.0 | 25.4 |

## Same-sample comparison (example): poster01 -> 1240x280

| Route | Total | DINOv2 CLS cosine x100 | DINOv2 patch cosine x100 | OCR char F1 x100 | OCR line similarity x100 | Palette histogram x100 | Low-res SSIM x100 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Reference | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| Deterministic route | 68.6 | 64.6 | 56.3 | 86.0 | 77.1 | 87.1 | 40.8 |
| Generative (Seedream) | 84.2 | 88.5 | 72.0 | 99.1 | 95.6 | 97.0 | 40.4 |

OCR text differences between the Seedream output and the reference (excerpt):

- ref "自出機享36個免息分期" -> candidate "36個免息分期" (similarity 0.78)
- candidate has extra text "出機享"

Comparison figure: `E:\PyProj\poster_adapter\eval_train10\figs\compare_poster01_1240x280.png` (left: reference, middle: Seedream, right: Expert deterministic).

## Paired comparison summary (70 shared pairs)

| Route | Samples | Total | DINOv2 CLS cosine x100 | DINOv2 patch cosine x100 | OCR char F1 x100 | OCR line similarity x100 | Palette histogram x100 | Low-res SSIM x100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Deterministic route (Expert adapter) | 70 | 60.7 | 71.1 | 44.2 | 69.7 | 65.2 | 70.4 | 27.7 |
| Generative route (Seedream) | 70 | 73.2 | 82.7 | 52.7 | 87.4 | 86.8 | 86.0 | 25.4 |
| Difference (generative - expert) | — | +12.4 | +11.6 | +8.5 | +17.7 | +21.6 | +15.6 | -2.3 |

Pairwise comparison (by total score): generative wins 62/70, ties 1, expert wins 7/70.

### Pairwise comparison: by poster

| Poster | Pairs | Expert mean | Generative mean | Diff (generative - expert) | Generative wins |
| --- | --- | --- | --- | --- | --- |
| poster01 | 7 | 74.9 | 80.1 | +5.2 | 6/7 |
| poster09 | 7 | 70.1 | 75.4 | +5.3 | 5/7 |
| poster13 | 7 | 75.8 | 73.6 | -2.2 | 3/7 |
| poster15 | 7 | 60.2 | 72.4 | +12.2 | 6/7 |
| poster31 | 7 | 54.0 | 69.6 | +15.6 | 7/7 |
| poster39 | 7 | 54.4 | 71.2 | +16.8 | 7/7 |
| poster46 | 7 | 55.6 | 74.5 | +18.9 | 7/7 |
| poster48 | 7 | 50.4 | 72.3 | +21.9 | 7/7 |
| poster50 | 7 | 57.8 | 74.4 | +16.7 | 7/7 |
| poster53 | 7 | 54.2 | 68.2 | +14.1 | 7/7 |

### Pairwise comparison: by size

| Size | Pairs | Expert mean | Generative mean | Diff (generative - expert) | Generative wins |
| --- | --- | --- | --- | --- | --- |
| 1240x280 | 10 | 58.5 | 75.4 | +16.9 | 10/10 |
| 1170x435 | 10 | 60.7 | 70.5 | +9.8 | 8/10 |
| 750x422 | 10 | 64.4 | 74.7 | +10.3 | 9/10 |
| 728x90 | 10 | 51.8 | 67.8 | +16.0 | 9/10 |
| 720x300 | 10 | 62.9 | 74.6 | +11.7 | 10/10 |
| 510x681 | 10 | 65.7 | 80.7 | +15.0 | 9/10 |
| 300x250 | 10 | 61.1 | 68.6 | +7.5 | 7/10 |

## Deterministic route detail (gen_expert)

| Poster | Sizes | Mean | Min | Min size | DINOv2 CLS cosine x100 | DINOv2 patch cosine x100 | OCR char F1 x100 | OCR line similarity x100 | Palette histogram x100 | Low-res SSIM x100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| poster01 | 7 | 74.9 | 62.4 | 728x90 | 74.5 | 63.1 | 90.1 | 84.9 | 91.1 | 41.1 |
| poster09 | 7 | 70.1 | 56.0 | 728x90 | 73.3 | 49.1 | 91.0 | 89.4 | 67.7 | 30.4 |
| poster13 | 7 | 75.8 | 72.4 | 1170x435 | 90.4 | 43.6 | 92.5 | 92.0 | 90.9 | 21.3 |
| poster15 | 7 | 60.2 | 40.9 | 728x90 | 74.5 | 35.2 | 74.1 | 71.8 | 70.9 | 10.4 |
| poster31 | 7 | 54.0 | 44.7 | 300x250 | 68.9 | 45.9 | 57.2 | 48.2 | 68.0 | 18.3 |
| poster39 | 7 | 54.4 | 48.2 | 1170x435 | 70.2 | 40.1 | 50.7 | 45.7 | 75.6 | 34.7 |
| poster46 | 7 | 55.6 | 49.4 | 1170x435 | 75.1 | 42.1 | 49.4 | 47.2 | 69.6 | 34.9 |
| poster48 | 7 | 50.4 | 38.3 | 728x90 | 56.3 | 38.0 | 53.6 | 44.1 | 64.6 | 42.4 |
| poster50 | 7 | 57.8 | 51.4 | 728x90 | 63.8 | 44.6 | 69.6 | 67.3 | 69.6 | 19.2 |
| poster53 | 7 | 54.2 | 37.3 | 728x90 | 64.1 | 40.4 | 68.5 | 61.7 | 36.1 | 24.0 |

### Per-size detail (deterministic route)

| Poster | Size | Total | DINOv2 CLS cosine x100 | DINOv2 patch cosine x100 | OCR char F1 x100 | OCR line similarity x100 | Palette histogram x100 | Low-res SSIM x100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| poster01 | 1240x280 | 68.6 | 64.6 | 56.3 | 86.0 | 77.1 | 87.2 | 40.8 |
| poster01 | 1170x435 | 77.7 | 67.8 | 61.0 | 100.0 | 96.8 | 91.2 | 52.5 |
| poster01 | 750x422 | 79.9 | 71.4 | 64.8 | 100.0 | 99.0 | 95.7 | 52.1 |
| poster01 | 728x90 | 62.4 | 72.4 | 56.5 | 67.4 | 51.3 | 81.8 | 34.9 |
| poster01 | 720x300 | 81.6 | 86.2 | 67.4 | 91.7 | 88.4 | 96.4 | 52.3 |
| poster01 | 510x681 | 76.3 | 67.8 | 63.0 | 100.0 | 100.0 | 91.1 | 34.8 |
| poster01 | 300x250 | 77.7 | 91.0 | 72.8 | 85.7 | 81.7 | 94.5 | 20.3 |
| poster09 | 1240x280 | 69.9 | 70.5 | 47.7 | 92.3 | 92.4 | 64.4 | 33.9 |
| poster09 | 1170x435 | 72.9 | 75.6 | 46.1 | 96.7 | 97.9 | 68.8 | 31.9 |
| poster09 | 750x422 | 72.2 | 72.3 | 46.4 | 96.7 | 97.9 | 76.7 | 28.8 |
| poster09 | 728x90 | 56.0 | 67.4 | 45.9 | 65.7 | 52.8 | 56.5 | 25.5 |
| poster09 | 720x300 | 70.7 | 72.0 | 46.2 | 93.3 | 93.5 | 70.1 | 31.8 |
| poster09 | 510x681 | 79.2 | 83.6 | 61.5 | 96.8 | 95.7 | 78.2 | 41.3 |
| poster09 | 300x250 | 69.7 | 71.9 | 50.2 | 95.6 | 95.7 | 59.5 | 19.8 |
| poster13 | 1240x280 | 75.1 | 89.3 | 44.5 | 88.2 | 80.4 | 92.2 | 37.1 |
| poster13 | 1170x435 | 72.4 | 86.2 | 29.8 | 95.2 | 98.0 | 87.2 | 11.8 |
| poster13 | 750x422 | 75.5 | 92.2 | 37.6 | 93.3 | 93.9 | 95.2 | 15.3 |
| poster13 | 728x90 | 76.8 | 85.3 | 48.6 | 98.0 | 89.0 | 87.7 | 30.9 |
| poster13 | 720x300 | 73.4 | 90.9 | 31.6 | 92.6 | 96.2 | 87.7 | 12.6 |
| poster13 | 510x681 | 82.2 | 96.2 | 72.2 | 88.5 | 96.2 | 92.6 | 25.8 |
| poster13 | 300x250 | 75.3 | 92.8 | 40.9 | 91.7 | 90.4 | 93.7 | 15.9 |
| poster15 | 1240x280 | 52.2 | 61.1 | 32.4 | 66.0 | 65.8 | 59.9 | 9.3 |
| poster15 | 1170x435 | 61.8 | 69.5 | 26.3 | 87.1 | 88.2 | 65.9 | 9.1 |
| poster15 | 750x422 | 66.6 | 79.2 | 29.1 | 88.3 | 90.7 | 73.1 | 12.0 |
| poster15 | 728x90 | 40.9 | 62.5 | 43.2 | 30.1 | 17.7 | 63.6 | 14.0 |
| poster15 | 720x300 | 60.5 | 67.8 | 26.9 | 83.9 | 86.1 | 68.2 | 8.4 |
| poster15 | 510x681 | 75.6 | 93.1 | 54.1 | 92.3 | 91.4 | 78.5 | 9.4 |
| poster15 | 300x250 | 63.7 | 88.4 | 34.1 | 70.8 | 62.9 | 87.3 | 10.7 |
| poster31 | 1240x280 | 48.7 | 72.8 | 43.7 | 41.9 | 30.6 | 61.0 | 19.0 |
| poster31 | 1170x435 | 53.1 | 71.0 | 47.0 | 51.8 | 40.2 | 70.9 | 20.5 |
| poster31 | 750x422 | 71.8 | 90.4 | 53.8 | 77.4 | 81.3 | 82.6 | 20.4 |
| poster31 | 728x90 | 46.1 | 56.6 | 44.1 | 50.0 | 39.0 | 53.8 | 17.9 |
| poster31 | 720x300 | 64.0 | 81.0 | 50.8 | 71.4 | 62.4 | 80.1 | 15.3 |
| poster31 | 510x681 | 49.8 | 63.6 | 44.1 | 51.2 | 39.5 | 64.1 | 21.0 |
| poster31 | 300x250 | 44.7 | 46.8 | 37.7 | 56.3 | 44.9 | 63.1 | 14.0 |
| poster39 | 1240x280 | 54.7 | 55.8 | 38.9 | 60.3 | 50.3 | 83.4 | 46.9 |
| poster39 | 1170x435 | 48.2 | 63.0 | 38.3 | 39.2 | 39.8 | 70.6 | 34.6 |
| poster39 | 750x422 | 54.1 | 74.4 | 33.9 | 51.4 | 40.8 | 72.1 | 35.5 |
| poster39 | 728x90 | 54.1 | 72.3 | 45.4 | 46.9 | 38.9 | 82.4 | 30.5 |
| poster39 | 720x300 | 53.2 | 73.5 | 35.0 | 44.4 | 47.0 | 74.8 | 33.8 |
| poster39 | 510x681 | 60.0 | 77.7 | 46.0 | 62.2 | 50.3 | 67.2 | 34.6 |
| poster39 | 300x250 | 56.4 | 74.9 | 43.0 | 50.5 | 52.5 | 78.6 | 26.8 |
| poster46 | 1240x280 | 57.9 | 80.3 | 42.6 | 50.9 | 47.5 | 65.9 | 39.2 |
| poster46 | 1170x435 | 49.4 | 62.8 | 38.0 | 45.1 | 42.9 | 63.8 | 35.3 |
| poster46 | 750x422 | 55.3 | 77.8 | 41.1 | 47.2 | 44.9 | 66.8 | 35.5 |
| poster46 | 728x90 | 54.6 | 75.4 | 44.3 | 49.0 | 41.2 | 64.8 | 33.7 |
| poster46 | 720x300 | 55.9 | 79.9 | 38.1 | 48.5 | 49.1 | 68.5 | 30.6 |
| poster46 | 510x681 | 60.3 | 79.5 | 47.8 | 50.0 | 51.1 | 87.8 | 38.4 |
| poster46 | 300x250 | 55.9 | 70.1 | 43.1 | 55.0 | 53.5 | 69.4 | 31.5 |
| poster48 | 1240x280 | 49.6 | 52.9 | 36.3 | 54.6 | 44.8 | 61.6 | 45.6 |
| poster48 | 1170x435 | 49.8 | 56.8 | 37.3 | 50.8 | 41.6 | 63.4 | 46.2 |
| poster48 | 750x422 | 49.0 | 54.9 | 34.5 | 52.8 | 42.1 | 63.8 | 43.3 |
| poster48 | 728x90 | 38.3 | 47.6 | 33.9 | 28.3 | 31.9 | 48.7 | 38.6 |
| poster48 | 720x300 | 53.9 | 64.1 | 38.6 | 57.9 | 44.2 | 64.4 | 43.8 |
| poster48 | 510x681 | 51.4 | 52.9 | 39.7 | 54.5 | 44.1 | 78.7 | 45.8 |
| poster48 | 300x250 | 60.6 | 64.7 | 46.0 | 76.1 | 60.0 | 71.4 | 33.9 |
| poster50 | 1240x280 | 58.7 | 60.7 | 42.4 | 75.2 | 70.0 | 73.6 | 21.5 |
| poster50 | 1170x435 | 58.4 | 64.2 | 42.8 | 71.6 | 73.7 | 64.8 | 18.8 |
| poster50 | 750x422 | 61.9 | 67.5 | 47.6 | 74.8 | 74.0 | 74.9 | 20.1 |
| poster50 | 728x90 | 51.4 | 62.3 | 43.9 | 55.9 | 49.3 | 64.2 | 19.0 |
| poster50 | 720x300 | 64.4 | 77.4 | 50.5 | 74.8 | 74.4 | 70.1 | 15.6 |
| poster50 | 510x681 | 52.8 | 54.7 | 42.2 | 63.6 | 63.8 | 70.3 | 17.8 |
| poster50 | 300x250 | 56.7 | 59.8 | 42.5 | 71.2 | 65.9 | 69.2 | 21.6 |
| poster53 | 1240x280 | 50.0 | 62.0 | 34.3 | 65.0 | 55.9 | 20.4 | 25.3 |
| poster53 | 1170x435 | 63.3 | 73.5 | 40.2 | 87.6 | 80.0 | 27.0 | 28.1 |
| poster53 | 750x422 | 57.7 | 64.1 | 40.4 | 78.5 | 73.4 | 38.1 | 21.3 |
| poster53 | 728x90 | 37.3 | 55.4 | 37.0 | 31.1 | 31.2 | 17.9 | 22.9 |
| poster53 | 720x300 | 51.6 | 59.2 | 40.0 | 68.0 | 60.8 | 30.5 | 21.8 |
| poster53 | 510x681 | 69.2 | 80.2 | 48.0 | 86.1 | 80.1 | 65.8 | 27.4 |
| poster53 | 300x250 | 50.0 | 54.6 | 42.9 | 63.2 | 50.6 | 52.7 | 21.2 |

## Generative route detail (Seedream)

| Poster | Sizes | Mean | Min | Min size | DINOv2 CLS cosine x100 | DINOv2 patch cosine x100 | OCR char F1 x100 | OCR line similarity x100 | Palette histogram x100 | Low-res SSIM x100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| poster01 | 7 | 80.1 | 69.2 | 728x90 | 84.6 | 64.5 | 94.7 | 87.7 | 93.3 | 44.2 |
| poster09 | 7 | 75.4 | 67.5 | 300x250 | 77.5 | 56.0 | 97.9 | 96.3 | 76.3 | 30.0 |
| poster13 | 7 | 73.6 | 55.1 | 1170x435 | 82.1 | 48.0 | 91.2 | 86.8 | 92.5 | 25.1 |
| poster15 | 7 | 72.4 | 63.5 | 300x250 | 83.4 | 44.3 | 90.2 | 94.8 | 86.6 | 13.5 |
| poster31 | 7 | 69.6 | 57.9 | 728x90 | 85.0 | 47.4 | 79.6 | 82.4 | 87.8 | 15.0 |
| poster39 | 7 | 71.2 | 63.5 | 300x250 | 81.7 | 49.1 | 83.8 | 84.4 | 85.2 | 25.5 |
| poster46 | 7 | 74.5 | 68.9 | 1170x435 | 81.7 | 56.2 | 86.3 | 86.7 | 83.7 | 38.3 |
| poster48 | 7 | 72.3 | 61.7 | 728x90 | 88.3 | 51.0 | 78.1 | 78.2 | 87.4 | 31.8 |
| poster50 | 7 | 74.4 | 68.0 | 728x90 | 89.0 | 54.0 | 88.5 | 90.8 | 89.8 | 9.9 |
| poster53 | 7 | 68.2 | 56.3 | 300x250 | 73.9 | 57.0 | 83.9 | 79.8 | 77.7 | 20.5 |

## Notes and limitations

- Reference = 100 measures similarity to the ground-truth creative, not absolute design quality; the two routes are directly comparable only on paired (same poster, same size) samples.
- The deterministic route re-parses and re-lays out the source poster, so its layout does not match the reference pixel-for-pixel; low DINO patch and SSIM are structural.
  Its copy comes from source OCR and may miss small text or wrap lines differently.
- The generative route repaints the image: layout and artwork may be closer to the reference, but copy may contain typos, omissions or redrawn glyphs, and brand assets are not original pixels.
  Client-exported images carry a 'Doubao AI generated' watermark (kept as-is in scoring, so OCR sees extra characters); API calls set `watermark=false` and have no watermark.
- The two routes may cover different sample counts (e.g. generative run for 7 other sizes); do not mix overview means — use the paired comparison and `scores.csv`.
- Elapsed 102.5s; details in `scores.csv`, OCR cache in `cache_ocr.json`.
