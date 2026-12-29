# Poster Adapter

Adapt one poster to all 8 ad sizes with two comparable routes:

- **Doubao Seedream** (`seedream_adapt.py`): a generative baseline that sends
  the source image plus a fixed prompt to the Volcengine Ark Seedream
  image-to-image API for each target size.
- **Expert** (`expert_adapt.py`): a deterministic, fully local pipeline that parses the
  source poster, plans a new layout per target size and renders it as HTML/CSS.
  No model API, real editable text, reproducible.

## Showcase (training set: Doubao Seedream vs Expert)

**Group 1 — Seedream wins: poster53 -> 720x300 (Seedream 73.2 vs Expert 51.6)**

![poster53 720x300 comparison](eval_train10/figs/compare_poster53_720x300.png)

**Group 2 — Expert wins: poster13 -> 1170x435 (Expert 72.4 vs Seedream 55.1)**

![poster13 1170x435 comparison](eval_train10/figs/compare_poster13_1170x435.png)

Each figure shows reference | Seedream (Doubao) | Expert; the number is the
similarity score out of 100 against the reference creative (reference = 100).

**Trade-offs at a glance**:

- **Doubao Seedream — better-looking, costs money**: clearly closer to the
  reference layout and artwork (73.2 vs 60.7 mean; 62 / 70 pairs won), especially
  on text-dense artwork posters; but it needs an online API call, about
  23 s and ~¥0.18 per image in our run (70 images ≈ 28 min / ¥12.6), and the
  output is a repainted bitmap — copy is not editable and may be duplicated,
  misspelled, clipped, or brand marks redrawn.
- **Expert — cheap, fast, controllable**: fully local and free (no API calls),
  deterministic and reproducible, ~5 s to produce all 8 sizes of a poster, with
  real editable text that is exact on clean-copy posters; but its similarity is
  lower (60.7), OCR misses stylised dense lettering, and wide strips lose small
  print.

## Overview

- **Input**: one source poster (`300x600` in the current dataset).
- **Output**: the poster re-laid-out for the other 7 sizes (the Expert route
  writes all 8 sizes including the source proportion):
  `300x600`, `510x681`, `300x250`, `720x300`, `750x422`, `1170x435`,
  `1240x280`, `728x90`.
- **Data**: `hk_retail_60_png/` holds 60 posters x 8 reference sizes;
  the training subset is 10 posters
  (`poster01, 09, 13, 15, 31, 39, 46, 48, 50, 53`) x 7 target sizes = 70 pairs.
- **Scoring**: each output is compared with the official reference image of the
  same poster and size; the score measures weighted similarity to that
  reference, not absolute design quality.

## Two routes

### Generative model: Doubao Seedream (`seedream_adapt.py`)

- Calls Volcengine Ark `POST /api/v3/images/generations` (image-to-image);
  default model `doubao-seedream-5-5-261028`.
- Sends the source PNG as a data URI plus a fixed prompt:
  `把这个图适配成{w}x{h}的条幅广告 要求包含所有内容、基本元素和背景风格不变 排版合理`.
- `size` is chosen near 2.4 MP on multiples of 32 to match the target aspect
  ratio; `watermark=false`, response returned as `b64_json`.
- Retries 429/5xx, skips existing files for resuming, logs each call to
  `<out>/_manifest.jsonl`. `prepare` resizes raw outputs offline to the exact
  target pixels for scoring.

### Expert: deterministic adapter (`expert_adapt.py`, three components)

**1. Parse** (`expert/parser.py`): RapidOCR reads text lines; a background
model separates flat/gradient/photo canvases; ink blobs are cut out as assets;
the poster is routed to one of four modes: `rich` (cards + corner brand),
`photo-band` (large photo with short caption), `artwork backdrop` (whole
text-free painting kept and copy re-typeset on top) or `legacy` (flat plate +
cut-outs). Output is a `Spec` of typed text elements, image assets, palette and
background.

**2. Plan** (`expert/planner.py`): `Spec` + target size -> layout dict. Four
ratio families share one planner (strip, banner, square, tall). Copy is chosen
by role/priority, font sizes scale from the canvas, colours are checked for
contrast, and the artwork route picks pinned / plate / composed variants
(salience-based row selection; composed wide layouts may lay the text-free
painting under the canvas behind a base-colour veil).

**3. Render** (`expert/renderer.py`, `expert/templates/`, `expert/static/fit.js`):
Jinja templates + local CSS are screenshotted in headless Chromium. `fit.js`
shrinks any text that overflows and reports layout issues; `expert_adapt.py` retries
with a compact layout when issues are found.

## Usage

```bash
pip install -r requirements.txt
```

**Seedream** (one command; put `ARK_API_KEY=...` in `.env` first, or pass
`--api-key`):

```bash
python seedream_adapt.py generate --posters 01,09,13,15,31,39,46,48,50,53 -o gen_Seedream_api
```

Raw Seedream outputs are resized to exact target pixels before scoring with:
`python seedream_adapt.py prepare --src gen_Seedream_api -o gen_Seedream_eval_api`

**Expert** (one command; writes 8 PNGs to the output folder):

```bash
python expert_adapt.py hk_retail_60_png/poster01_300x600.png -o gen_expert/poster01
```

## Evaluation

**Principle**: `eval/score.py` compares each candidate with the reference image
for the same (poster, size); comparing the reference with itself yields 100.0
on every metric. Each metric is in `[0, 1]`, shown x100 in the tables, and
grouped into four dimensions:

1. **Visual semantics & layout — DINOv2 (weight 0.45)**
   - **DINOv2 CLS cosine (0.30)**: both images are resized to 224x224 and passed
     through DINOv2 ViT-S/14; the cosine between the global CLS embeddings
     (clipped to `[0, 1]`) measures semantic similarity — same subject, scene
     and overall visual style.
   - **DINOv2 patch cosine (0.15)**: the 256 patch tokens form a fixed 16x16
     grid; the mean per-cell cosine measures whether content sits in the same
     places, i.e. layout / regional structure.
2. **Copy accuracy & structure — OCR (weight 0.35)**
   - **OCR character F1 (0.22)**: RapidOCR reads both images; text is
     normalised (NFKC, lower-case, alphanumeric only) and compared as a
     character multiset F1 = `2PR / (P + R)`. It measures what characters are
     present and penalises missing, extra or misread copy.
   - **OCR line similarity (0.13)**: each reference line is matched to its most
     similar candidate line (difflib edit ratio), weighted by reference line
     length and averaged. It measures line grouping and reading order.
3. **Palette — colour histogram (weight 0.08)**: both images are resized to
   128x128 and quantised to 4 levels per RGB channel (4x4x4 = 64 bins); the
   score is the histogram intersection `sum(min(p_ref, p_cand))`, measuring
   brand colour distribution.
4. **Tonal layout — SSIM (weight 0.12)**: both images are converted to 96x96
   grayscale thumbnails; the mean SSIM (Gaussian window, `c1=0.01^2`,
   `c2=0.03^2`, clipped to `[0, 1]`) measures low-resolution light/dark
   structure, tolerant to fine text and texture.

**Final score**: `score_pair()` computes the weighted sum and scales it to
0–100:

```
Score = 100 x (0.30*CLS + 0.15*patch + 0.22*OCR_F1 + 0.13*line
               + 0.08*palette + 0.12*SSIM)
```

For example, Seedream on poster53 720x300 scores
`100 x (0.30*0.838 + 0.15*0.611 + 0.22*0.892 + 0.13*0.857 + 0.08*0.755 + 0.12*0.172) = 73.2`.
Report means are unweighted averages of the 70 pair scores.

```bash
python eval/score.py --det gen_expert --gen gen_Seedream_eval_api --gen-name Seedream \
  --skip-size 300x600 --posters 01,09,13,15,31,39,46,48,50,53 --out eval_train10
```

**Results on the training set** (70 pairs):

| Route | Mean | CLS | Patch | OCR F1 | Line | Palette | SSIM |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Doubao Seedream 5.5 | **73.2** | **82.7** | **52.7** | **87.4** | **86.8** | **86.0** | 25.4 |
| Expert | 60.7 | 71.1 | 44.2 | 69.7 | 65.2 | 70.4 | **27.7** |
| Difference (Seedream − Expert) | +12.4 | +11.6 | +8.5 | +17.7 | +21.6 | +15.6 | -2.3 |

- Seedream wins 62 / 70 pairs, Expert wins 7, 1 is a tie (poster09 1170x435,
  0.001 points); Seedream leads the mean on all 7 sizes.
- Seedream is clearly ahead on text-dense artwork posters (31/39/46/48/50,
  +15.6 to +21.9) but can duplicate or misspell copy, clip text, leave stray
  bands and redraw brand marks.
- Expert is best where copy is clean and flat: poster13 is its only winning
  poster (75.8 vs 73.6, 4 / 7 sizes) and poster01 / poster09 are within ~5
  points; its output is exact editable text, offline and deterministic. Its
  weak spots are OCR recall on those text-dense posters and narrow strips
  (`728x90`, `1240x280`).

Full detail: `eval_train10/report.md` (auto-generated, English), `scores.csv`
(141 rows incl. the reference self-check), `figs/` (comparison figures), `sheets/`
(per-poster contact sheets). Chinese narrative report: `docs/测评报告.md`.

## Project layout

```
seedream_adapt.py            Seedream route CLI (generate / prepare)
expert_adapt.py              Expert route CLI (one poster -> 8 PNGs)
expert/                      Expert pipeline: sizes, spec, ocr, imaging, parser, planner, renderer
  templates/layouts/         Jinja layout templates + base.css (legacy / rich / photo / backdrop)
  static/                    fit.js (text fitting + issue detection) and NotoSansSC-VF.ttf
eval/score.py                paired scoring CLI (requirements in eval/requirements.txt)
eval_train10/                training-set evaluation: report.md, scores.csv, figs/, sheets/
docs/                        Chinese notes: 测评报告.md (training-set evaluation report),
                             seedream_eval_cn.md (Seedream route + eval),
                             parse_walkthrough_cn.md, key_discriminators_cn.md, design notes
.env.example                 ARK_API_KEY placeholder (copy to .env)
```

## Notes

- **Setup**: `pip install -r requirements.txt` for the two routes;
  `pip install -r eval/requirements.txt` for scoring. The renderer uses local
  Microsoft Edge via Playwright (falls back to bundled Chromium; override with
  `EXPERT_BROWSER_CHANNEL`; the legacy `POSTER_BROWSER_CHANNEL` is still honoured). DINOv2 ViT-S/14 is downloaded on first score run.
- **Never commit `.env`** or hardcode API keys.
- **Tuning scope**: layout changes were tuned on the 10-poster training set and
  checked for zero per-pair score drop on the 70 pairs. A holdout check on 5
  unseen posters (02/07/14/16/17) averaged about +0.5 point, with two small
  regressions on poster16 (300x250 -1.4, 750x422 -1.3).
- **Known limits**: the Expert parser is OCR + pixel heuristics (no VLM); dense
  stylised lettering is the main OCR failure mode, and artwork-backdrop layouts
  are a re-composition rather than a repaint, so wide strips lose small print.
