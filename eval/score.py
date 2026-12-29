"""Score adapter outputs and generative outputs against the reference set.

The reference PNG of the same (poster, target size) is ground truth: comparing
a reference with itself yields 100.0 on every metric by construction. Any
candidate (deterministic adapter or generative model) is scored by how similar
it is to that reference:

  dino_cls    DINOv2 ViT-S/14 CLS embedding cosine           (visual semantics)
  dino_patch  mean DINOv2 patch-token cosine on a 16x16 grid (layout / regions)
  text_f1     OCR character-multiset F1                      (copy accuracy)
  text_line   length-weighted OCR line edit similarity       (copy structure)
  palette     4x4x4 RGB histogram intersection               (brand palette)
  ssim        SSIM of 96x96 grayscale thumbnails             (low-level layout)

  score = 100 * (0.30*dino_cls + 0.15*dino_patch + 0.22*text_f1
                 + 0.13*text_line + 0.08*palette + 0.12*ssim)

Usage:
    python eval/score.py                 # score gen_expert/* and gen_Seedream_eval_api/*
    python eval/score.py --det gen_expert --gen gen_Seedream_eval_api --gen-name Seedream --out eval_train10
"""
from __future__ import annotations

import argparse
import csv
import difflib
import json
import math
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from expert import ocr  # noqa: E402
from expert.sizes import SIZES  # noqa: E402

WEIGHTS = {
    "dino_cls": 0.30,
    "dino_patch": 0.15,
    "text_f1": 0.22,
    "text_line": 0.13,
    "palette": 0.08,
    "ssim": 0.12,
}
METRICS = list(WEIGHTS)
LABELS = {
    "dino_cls": "DINOv2 CLS cosine",
    "dino_patch": "DINOv2 patch cosine",
    "text_f1": "OCR char F1",
    "text_line": "OCR line similarity",
    "palette": "Palette histogram",
    "ssim": "Low-res SSIM",
}
NORM_TEXT_KEYS = ("text_f1", "text_line")


# --------------------------------------------------------------------------- OCR
class OcrCache:
    def __init__(self, path: Path):
        self.path = path
        self.data: dict[str, list[str]] = {}
        if path.exists():
            try:
                self.data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                self.data = {}

    def lines(self, img_path: Path) -> list[str]:
        st = img_path.stat()
        key = f"{img_path.resolve()}|{int(st.st_mtime)}|{st.st_size}"
        if key not in self.data:
            pil = Image.open(img_path).convert("RGB")
            self.data[key] = [ln.text.strip() for ln in ocr.recognize(pil) if ln.score >= 0.5 and ln.text.strip()]
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.data, ensure_ascii=False), encoding="utf-8")
        return self.data[key]


def norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    return "".join(ch for ch in s if ch.isalnum())


def char_f1(ref_lines: list[str], cand_lines: list[str]) -> float:
    a = Counter(norm_text("".join(ref_lines)))
    b = Counter(norm_text("".join(cand_lines)))
    if not a and not b:
        return 1.0
    inter = sum((a & b).values())
    p = inter / max(1, sum(b.values()))
    r = inter / max(1, sum(a.values()))
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def line_sim(ref_lines: list[str], cand_lines: list[str]) -> float:
    rl = [norm_text(t) for t in ref_lines]
    cl = [norm_text(t) for t in cand_lines]
    rl = [x for x in rl if x]
    cl = [x for x in cl if x]
    if not rl:
        return 1.0 if not cl else 0.0
    tot = wsum = 0.0
    for a in rl:
        best = max((difflib.SequenceMatcher(None, a, b).ratio() for b in cl), default=0.0)
        tot += best * len(a)
        wsum += len(a)
    return tot / max(1.0, wsum)


# ------------------------------------------------------------------------ images
def palette_sim(ref_path: Path, cand_path: Path) -> float:
    def hist(path: Path) -> np.ndarray:
        arr = np.asarray(Image.open(path).convert("RGB").resize((128, 128), Image.BILINEAR))
        q = (arr // 64).astype(np.int32)
        idx = q[..., 0] * 16 + q[..., 1] * 4 + q[..., 2]
        h = np.bincount(idx.ravel(), minlength=64).astype(np.float64)
        return h / max(1.0, h.sum())

    return float(np.minimum(hist(ref_path), hist(cand_path)).sum())


def ssim_sim(ref_path: Path, cand_path: Path, n: int = 96) -> float:
    def prep(path: Path) -> np.ndarray:
        return np.asarray(Image.open(path).convert("L").resize((n, n), Image.BILINEAR), dtype=np.float64) / 255.0

    a, b = prep(ref_path), prep(cand_path)
    c1, c2 = 0.01**2, 0.03**2
    mu_a = cv2.GaussianBlur(a, (7, 7), 1.5)
    mu_b = cv2.GaussianBlur(b, (7, 7), 1.5)
    va = cv2.GaussianBlur(a * a, (7, 7), 1.5) - mu_a**2
    vb = cv2.GaussianBlur(b * b, (7, 7), 1.5) - mu_b**2
    cov = cv2.GaussianBlur(a * b, (7, 7), 1.5) - mu_a * mu_b
    s = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a**2 + mu_b**2 + c1) * (va + vb + c2))
    return float(np.clip(s.mean(), 0.0, 1.0))


class Dino:
    """DINOv2 ViT-S/14 embeddings (CLS + 16x16 patch tokens) on CPU."""

    def __init__(self, size: int = 224):
        import os

        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        import timm
        import torch

        self.torch = torch
        self.size = size
        self.model = timm.create_model(
            "vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, dynamic_img_size=True
        )
        self.model.eval()
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
        self._cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def embed(self, path: Path) -> tuple[np.ndarray, np.ndarray]:
        key = str(path.resolve())
        if key in self._cache:
            return self._cache[key]
        im = Image.open(path).convert("RGB").resize((self.size, self.size), Image.BICUBIC)
        x = (np.asarray(im, dtype=np.float32) / 255.0 - self.mean) / self.std
        t = self.torch.from_numpy(x.transpose(2, 0, 1)[None].copy())
        with self.torch.no_grad():
            tok = self.model.forward_features(t)
        tok = tok.squeeze(0).numpy()  # (1 + grid*grid, dim)
        grid = self.size // 14
        if tok.shape[0] != 1 + grid * grid:
            raise RuntimeError(f"unexpected DINO token shape {tok.shape}")
        cls = tok[0]
        cls = cls / max(1e-8, float(np.linalg.norm(cls)))
        patches = tok[1:]
        patches = patches / np.maximum(1e-8, np.linalg.norm(patches, axis=1, keepdims=True))
        self._cache[key] = (cls, patches)
        return cls, patches


def dino_sims(dino: Dino, ref_path: Path, cand_path: Path) -> tuple[float, float]:
    rc, rp = dino.embed(ref_path)
    cc, cp = dino.embed(cand_path)
    cls = float(np.clip(rc @ cc, 0.0, 1.0))
    patch = float(np.clip((rp * cp).sum(axis=1).mean(), 0.0, 1.0))
    return cls, patch


# ---------------------------------------------------------------------- scoring
def score_pair(ref_path: Path, cand_path: Path, dino: Dino, ocr_cache: OcrCache) -> dict:
    cls, patch = dino_sims(dino, ref_path, cand_path)
    ref_lines = ocr_cache.lines(ref_path)
    cand_lines = ocr_cache.lines(cand_path)
    m = {
        "dino_cls": cls,
        "dino_patch": patch,
        "text_f1": char_f1(ref_lines, cand_lines),
        "text_line": line_sim(ref_lines, cand_lines),
        "palette": palette_sim(ref_path, cand_path),
        "ssim": ssim_sim(ref_path, cand_path),
    }
    m["score"] = 100.0 * sum(WEIGHTS[k] * m[k] for k in WEIGHTS)
    return m


def _poster_from_name(name: str) -> str | None:
    mt = re.search(r"poster[_\-]?(\d+)", name)
    return f"poster{int(mt.group(1)):02d}" if mt else None


def _size_from_name(name: str) -> str | None:
    for key in SIZES:
        if re.search(rf"(?:^|[_\-.]){re.escape(key)}(?:$|[_\-.])", name):
            return key
    return None


def discover_det(det_root: Path, ref_root: Path, skip_sizes: set[str] | None = None) -> list[tuple[str, str, Path, Path]]:
    skip_sizes = skip_sizes or set()
    out = []
    seen: set[tuple[str, str]] = set()
    if not det_root.exists():
        return out
    for d in sorted(det_root.iterdir()):
        # accept poster09 and poster09_300x600 style folders
        mt = re.match(r"poster[_\-]?(\d+)(?:$|[_\-.])", d.name)
        if not (d.is_dir() and mt):
            continue
        poster = f"poster{int(mt.group(1)):02d}"
        for key in SIZES:
            if key in skip_sizes or (poster, key) in seen:
                continue
            png = d / f"{key}.png"
            if not png.exists():
                continue
            ref = ref_root / f"{poster}_{key}.png"
            if ref.exists():
                seen.add((poster, key))
                out.append((poster, key, ref, png))
    out.sort(key=lambda t: (int(t[0].replace("poster", "")), list(SIZES).index(t[1])))
    return out


def discover_gen(gen_root: Path, ref_root: Path, skip_sizes: set[str] | None = None) -> list[tuple[str, str, Path, Path]]:
    skip_sizes = skip_sizes or set()
    out = []
    if not gen_root.exists():
        return out
    candidates: list[tuple[str, Path]] = []
    # nested layout: <gen>/posterXX/*.png (raw client/API outputs or normalized <key>.png)
    for d in sorted(gen_root.iterdir()):
        if not d.is_dir():
            continue
        poster = _poster_from_name(d.name)
        if poster:
            candidates += [(poster, p) for p in sorted(d.glob("*.png"))]
    # flat layout: <gen>/poster...png (legacy single-poster folder)
    for png in sorted(gen_root.glob("*.png")):
        poster = _poster_from_name(png.name)
        if poster:
            candidates.append((poster, png))
    seen: set[tuple[str, str]] = set()
    for poster, png in candidates:
        if png.name.startswith("_"):
            continue
        key = _size_from_name(png.stem)
        if key is None:
            with Image.open(png) as im:
                ar = im.width / im.height
            key = min(SIZES, key=lambda k: abs(math.log(ar / (SIZES[k][0] / SIZES[k][1]))))
        if key in skip_sizes or (poster, key) in seen:
            continue
        ref = ref_root / f"{poster}_{key}.png"
        if not ref.exists():
            continue
        seen.add((poster, key))
        out.append((poster, key, ref, png))
    out.sort(key=lambda t: (int(t[0].replace("poster", "")), list(SIZES).index(t[1])))
    return out


def fmt_row(name: str, rows: list[dict], n: int) -> str:
    avg = {k: float(np.mean([r[k] for r in rows])) if rows else 0.0 for k in METRICS}
    cells = [name, str(n), f"{np.mean([r['score'] for r in rows]):.1f}"]
    cells += [f"{avg[k] * 100:.1f}" for k in METRICS]
    return "| " + " | ".join(cells) + " |"


def text_diff_report(ref_lines: list[str], cand_lines: list[str], limit: int = 8) -> list[str]:
    rl = [(t, norm_text(t)) for t in ref_lines if norm_text(t)]
    cl = [(t, norm_text(t)) for t in cand_lines if norm_text(t)]
    used = set()
    diffs = []
    for rt, rn in rl:
        best_i, best = -1, 0.0
        for i, (ct, cn) in enumerate(cl):
            if i in used:
                continue
            r = difflib.SequenceMatcher(None, rn, cn).ratio()
            if r > best:
                best, best_i = r, i
        if best >= 0.88 and best_i >= 0:
            used.add(best_i)
            continue
        if best_i >= 0 and best >= 0.45:
            used.add(best_i)
            diffs.append(f'ref "{rt}" -> candidate "{cl[best_i][0]}" (similarity {best:.2f})')
        else:
            diffs.append(f'ref "{rt}" -> missing in candidate')
    for i, (ct, _cn) in enumerate(cl):
        if i not in used:
            diffs.append(f'candidate has extra text "{ct}"')
    return diffs[:limit]


def make_compare_figure(out_path: Path, ref_path: Path, det_path: Path | None, gen_path: Path,
                        rows: dict[str, dict], gen_label: str = "Seedream") -> None:
    panels = [("Reference (100.0)", ref_path),
              (f"{gen_label} {rows['gen']['score']:.1f}", gen_path)]
    if det_path is not None:
        panels.append((f"Expert {rows['det']['score']:.1f}", det_path))
    W = 760
    imgs = []
    for label, p in panels:
        im = Image.open(p).convert("RGB")
        h = int(round(im.height * W / im.width))
        imgs.append((label, im.resize((W, h), Image.LANCZOS)))
    gap, top = 26, 44
    H = max(im.height for _, im in imgs)
    canvas = Image.new("RGB", (W * len(imgs) + gap * (len(imgs) + 1), H + top + gap), (24, 24, 24))
    d = ImageDraw.Draw(canvas)
    x = gap
    for label, im in imgs:
        d.text((x, 12), label, fill=(240, 240, 240))
        canvas.paste(im, (x, top))
        x += W + gap
    canvas.save(out_path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", default=str(ROOT / "gen_expert"))
    ap.add_argument("--gen", default=str(ROOT / "gen_Seedream_eval_api"))
    ap.add_argument("--gen-name", default="Seedream", help="label used in the report for the generative route")
    ap.add_argument("--ref", default=str(ROOT / "hk_retail_60_png"))
    ap.add_argument("--out", default=str(ROOT / "eval"))
    ap.add_argument("--skip-gen", action="store_true")
    ap.add_argument("--skip-size", action="append", default=[],
                    help="exclude a target size, e.g. --skip-size 300x600 (repeatable / comma separated)")
    ap.add_argument("--posters", default="", help="only score these poster ids, e.g. 09,13,15")
    ap.add_argument("--gen-note", default="", help="optional sentence appended to the report notes")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_root = Path(args.ref)
    t0 = time.time()
    dino = Dino()
    ocr_cache = OcrCache(out_dir / "cache_ocr.json")
    gen_name = args.gen_name

    skip_sizes: set[str] = set()
    for item in args.skip_size:
        for part in re.split(r"[,\s]+", item.strip()):
            if part:
                skip_sizes.add(part)
    allowed_posters: set[str] | None = None
    if args.posters.strip():
        allowed_posters = {f"poster{int(x):02d}" for x in re.findall(r"\d+", args.posters)}

    det_cases = [
        c for c in discover_det(Path(args.det), ref_root, skip_sizes)
        if allowed_posters is None or c[0] in allowed_posters
    ]
    gen_cases = [] if args.skip_gen else [
        c for c in discover_gen(Path(args.gen), ref_root, skip_sizes)
        if allowed_posters is None or c[0] in allowed_posters
    ]
    print(f"det cases: {len(det_cases)}, gen cases: {len(gen_cases)}")

    records: list[dict] = []
    # identity self-check
    if det_cases:
        ref0 = det_cases[0][2]
        m = score_pair(ref0, ref0, dino, ocr_cache)
        records.append({"route": "reference", "poster": det_cases[0][0], "size": det_cases[0][1], "cand": str(ref0), **m})

    for poster, size, ref, cand in det_cases:
        m = score_pair(ref, cand, dino, ocr_cache)
        records.append({"route": "det", "poster": poster, "size": size, "cand": str(cand), **m})
    for poster, size, ref, cand in gen_cases:
        m = score_pair(ref, cand, dino, ocr_cache)
        records.append({"route": "gen", "poster": poster, "size": size, "cand": str(cand), **m})

    # CSV
    with open(out_dir / "scores.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["route", "poster", "size", "score"] + METRICS + ["cand"])
        w.writeheader()
        for r in records:
            w.writerow({k: (round(r[k], 4) if isinstance(r.get(k), float) else r.get(k)) for k in w.fieldnames})

    det_rows = [r for r in records if r["route"] == "det"]
    gen_rows = [r for r in records if r["route"] == "gen"]
    ref_rows = [r for r in records if r["route"] == "reference"]

    md: list[str] = []
    md.append("# Poster Adaptation Scoring Report (reference = 100)")
    md.append("")
    md.append("The official reference image (`hk_retail_60_png`) is treated as the ground truth: "
              "compared with itself every metric is 1.0 and the total score is 100.0. "
              f"The deterministic route (`{Path(args.det).name}` outputs) and the generative route (`{gen_name}`) "
              "are scored against the same reference with the same formula; the score measures similarity "
              "to the reference, not absolute design quality.")
    md.append("")
    md.append("## Scoring method")
    md.append("")
    md.append("| Metric | Weight | What it measures | Implementation |")
    md.append("| --- | --- | --- | --- |")
    desc = {
        "dino_cls": ("semantics / subject / overall look", "cosine of DINOv2 ViT-S/14 CLS embeddings"),
        "dino_patch": ("layout / regional placement", "mean cosine of DINOv2 16x16 patch tokens"),
        "text_f1": ("copy accuracy and completeness", "RapidOCR normalised character-multiset F1"),
        "text_line": ("line-level copy structure", "length-weighted OCR line edit similarity (best match in candidate)"),
        "palette": ("brand colours", "RGB 4x4x4 histogram intersection"),
        "ssim": ("low-level composition (light/dark blocks)", "SSIM on 96x96 grayscale thumbnails"),
    }
    for k, w in WEIGHTS.items():
        what, how = desc[k]
        md.append(f"| `{k}` {LABELS[k]} | {w:.2f} | {what} | {how} |")
    md.append("")
    md.append("Total score = 100 x sum(weight x metric). Every metric equals 1.0 on identical images (reference self-check = 100.0).")
    md.append("")
    md.append("## Overview")
    md.append("")
    head = "| Route | Samples | Total | " + " | ".join(f"{LABELS[k]} x100" for k in METRICS) + " |"
    md.append(head)
    md.append("| --- | --- | --- | " + " | ".join(["---"] * len(METRICS)) + " |")
    if ref_rows:
        md.append(fmt_row("Reference (self-check, 100 baseline)", ref_rows, len(ref_rows)))
    md.append(fmt_row("Deterministic route (Expert adapter)", det_rows, len(det_rows)))
    if gen_rows:
        md.append(fmt_row(f"Generative route ({gen_name})", gen_rows, len(gen_rows)))
    md.append("")

    # paired comparisons (same poster + same size)
    det_map = {(r["poster"], r["size"]): r for r in det_rows}
    paired = [(det_map[(g["poster"], g["size"])], g) for g in gen_rows if (g["poster"], g["size"]) in det_map]
    fig_label = "Seedream" if "seed" in gen_name.lower() else "Gen"

    def _outcome(d_: dict, g_: dict) -> int:
        """1 = generative wins, -1 = expert wins, 0 = tie (within 0.001 point)."""
        diff = g_["score"] - d_["score"]
        if abs(diff) <= 0.001:
            return 0
        return 1 if diff > 0 else -1

    if paired:
        d, g = paired[0]
        md.append(f"## Same-sample comparison (example): {g['poster']} -> {g['size']}")
        md.append("")
        md.append("| Route | Total | " + " | ".join(f"{LABELS[k]} x100" for k in METRICS) + " |")
        md.append("| --- | --- | " + " | ".join(["---"] * len(METRICS)) + " |")
        md.append("| Reference | 100.0 | " + " | ".join(["100.0"] * len(METRICS)) + " |")
        md.append(f"| Deterministic route | {d['score']:.1f} | " + " | ".join(f"{d[k] * 100:.1f}" for k in METRICS) + " |")
        md.append(f"| Generative ({gen_name}) | {g['score']:.1f} | " + " | ".join(f"{g[k] * 100:.1f}" for k in METRICS) + " |")
        md.append("")
        ref_path = ref_root / f"{g['poster']}_{g['size']}.png"
        ref_lines = ocr_cache.lines(ref_path)
        gen_lines = ocr_cache.lines(Path(g["cand"]))
        diffs = text_diff_report(ref_lines, gen_lines)
        md.append(f"OCR text differences between the {gen_name} output and the reference (excerpt):")
        md.append("")
        for line in diffs or ["(no significant difference)"]:
            md.append(f"- {line}")
        md.append("")
        det_path = Path(d["cand"])
        if det_path.exists():
            fig_name = f"compare_{g['poster']}_{g['size']}.png"
            fig_path = out_dir / "figs" / fig_name
            fig_path.parent.mkdir(parents=True, exist_ok=True)
            make_compare_figure(fig_path, ref_path, det_path, Path(g["cand"]), {"det": d, "gen": g}, gen_label=fig_label)
            md.append(f"Comparison figure: `{fig_path}` (left: reference, middle: {gen_name}, right: Expert deterministic).")
            md.append("")

    if len(paired) > 1:
        n = len(paired)

        def _avg(sub: list[dict]) -> dict:
            return {k: float(np.mean([r[k] for r in sub])) for k in METRICS + ["score"]}

        da, ga = _avg([d for d, _ in paired]), _avg([g for _, g in paired])
        md.append(f"## Paired comparison summary ({n} shared pairs)")
        md.append("")
        md.append("| Route | Samples | Total | " + " | ".join(f"{LABELS[k]} x100" for k in METRICS) + " |")
        md.append("| --- | --- | --- | " + " | ".join(["---"] * len(METRICS)) + " |")
        md.append(f"| Deterministic route (Expert adapter) | {n} | {da['score']:.1f} | " + " | ".join(f"{da[k] * 100:.1f}" for k in METRICS) + " |")
        md.append(f"| Generative route ({gen_name}) | {n} | {ga['score']:.1f} | " + " | ".join(f"{ga[k] * 100:.1f}" for k in METRICS) + " |")
        md.append(f"| Difference (generative - expert) | — | {ga['score'] - da['score']:+.1f} | " + " | ".join(f"{(ga[k] - da[k]) * 100:+.1f}" for k in METRICS) + " |")
        md.append("")
        wins = sum(1 for d, g in paired if _outcome(d, g) > 0)
        ties = sum(1 for d, g in paired if _outcome(d, g) == 0)
        md.append(f"Pairwise comparison (by total score): generative wins {wins}/{n}, ties {ties}, expert wins {n - wins - ties}/{n}.")
        md.append("")
        posters = sorted({d["poster"] for d, _ in paired}, key=lambda s: int(s.replace("poster", "")))
        md.append("### Pairwise comparison: by poster")
        md.append("")
        md.append("| Poster | Pairs | Expert mean | Generative mean | Diff (generative - expert) | Generative wins |")
        md.append("| --- | --- | --- | --- | --- | --- |")
        for p in posters:
            ps = [(d, g) for d, g in paired if d["poster"] == p]
            dm = float(np.mean([d["score"] for d, _ in ps]))
            gm = float(np.mean([g["score"] for _, g in ps]))
            w = sum(1 for d, g in ps if _outcome(d, g) > 0)
            md.append(f"| {p} | {len(ps)} | {dm:.1f} | {gm:.1f} | {gm - dm:+.1f} | {w}/{len(ps)} |")
        md.append("")
        md.append("### Pairwise comparison: by size")
        md.append("")
        md.append("| Size | Pairs | Expert mean | Generative mean | Diff (generative - expert) | Generative wins |")
        md.append("| --- | --- | --- | --- | --- | --- |")
        for key in SIZES:
            if key in skip_sizes:
                continue
            ps = [(d, g) for d, g in paired if d["size"] == key]
            if not ps:
                continue
            dm = float(np.mean([d["score"] for d, _ in ps]))
            gm = float(np.mean([g["score"] for _, g in ps]))
            w = sum(1 for d, g in ps if _outcome(d, g) > 0)
            md.append(f"| {key} | {len(ps)} | {dm:.1f} | {gm:.1f} | {gm - dm:+.1f} | {w}/{len(ps)} |")
        md.append("")

    # per-poster summary of deterministic route
    if det_rows:
        md.append(f"## Deterministic route detail ({Path(args.det).name})")
        md.append("")
        md.append("| Poster | Sizes | Mean | Min | Min size | " + " | ".join(f"{LABELS[k]} x100" for k in METRICS) + " |")
        md.append("| --- | --- | --- | --- | --- | " + " | ".join(["---"] * len(METRICS)) + " |")
        posters = sorted({r["poster"] for r in det_rows}, key=lambda s: int(s.replace("poster", "")))
        for p in posters:
            rs = [r for r in det_rows if r["poster"] == p]
            mn = min(rs, key=lambda r: r["score"])
            cells = [p, str(len(rs)), f"{np.mean([r['score'] for r in rs]):.1f}", f"{mn['score']:.1f}", mn["size"]]
            cells += [f"{np.mean([r[k] for r in rs]) * 100:.1f}" for k in METRICS]
            md.append("| " + " | ".join(cells) + " |")
        md.append("")
        md.append("### Per-size detail (deterministic route)")
        md.append("")
        md.append("| Poster | Size | Total | " + " | ".join(f"{LABELS[k]} x100" for k in METRICS) + " |")
        md.append("| --- | --- | --- | " + " | ".join(["---"] * len(METRICS)) + " |")
        for r in det_rows:
            md.append(
                f"| {r['poster']} | {r['size']} | {r['score']:.1f} | "
                + " | ".join(f"{r[k] * 100:.1f}" for k in METRICS)
                + " |"
            )
        md.append("")

    if gen_rows:
        md.append(f"## Generative route detail ({gen_name})")
        md.append("")
        md.append("| Poster | Sizes | Mean | Min | Min size | " + " | ".join(f"{LABELS[k]} x100" for k in METRICS) + " |")
        md.append("| --- | --- | --- | --- | --- | " + " | ".join(["---"] * len(METRICS)) + " |")
        posters = sorted({r["poster"] for r in gen_rows}, key=lambda s: int(s.replace("poster", "")))
        for p in posters:
            rs = [r for r in gen_rows if r["poster"] == p]
            mn = min(rs, key=lambda r: r["score"])
            cells = [p, str(len(rs)), f"{np.mean([r['score'] for r in rs]):.1f}", f"{mn['score']:.1f}", mn["size"]]
            cells += [f"{np.mean([r[k] for r in rs]) * 100:.1f}" for k in METRICS]
            md.append("| " + " | ".join(cells) + " |")
        md.append("")

    md.append("## Notes and limitations")
    md.append("")
    md.append("- Reference = 100 measures similarity to the ground-truth creative, not absolute design quality; the two routes are directly comparable only on paired (same poster, same size) samples.")
    md.append("- The deterministic route re-parses and re-lays out the source poster, so its layout does not match the reference pixel-for-pixel; low DINO patch and SSIM are structural.")
    md.append("  Its copy comes from source OCR and may miss small text or wrap lines differently.")
    md.append("- The generative route repaints the image: layout and artwork may be closer to the reference, but copy may contain typos, omissions or redrawn glyphs, and brand assets are not original pixels.")
    md.append("  Client-exported images carry a 'Doubao AI generated' watermark (kept as-is in scoring, so OCR sees extra characters); API calls set `watermark=false` and have no watermark.")
    md.append("- The two routes may cover different sample counts (e.g. generative run for 7 other sizes); do not mix overview means — use the paired comparison and `scores.csv`.")
    if args.gen_note:
        md.append(f"- {args.gen_note}")
    md.append(f"- Elapsed {time.time() - t0:.1f}s; details in `scores.csv`, OCR cache in `cache_ocr.json`.")
    (out_dir / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {out_dir / 'report.md'} ({len(records)} rows, {time.time() - t0:.1f}s)")
    for r in records[:3]:
        print(r["route"], r["poster"], r["size"], round(r["score"], 1))


if __name__ == "__main__":
    main()
