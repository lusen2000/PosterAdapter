"""Heuristic poster parser: OCR + pixel analysis -> Spec.

Steps:
  1. fit the background model (flat / gradient / photo)
  2. OCR text lines
  3. find ink blobs -> logos / visuals (with soft cutout); blobs covered by text
     are skipped because text is always re-typeset from OCR
  4. classify text lines into brand / headline / subhead / price / date / cta /
     disclaimer and sample their ink colours
  5. photo backgrounds: locate the large photographic region (model / product
     band) and keep it as a hero visual on a flat dominant-colour backdrop
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from . import ocr
from .imaging import (
    cutout_rgba,
    dominant_color,
    extract_palette,
    fit_backdrop,
    fit_background,
    from_hex,
    ink_mask,
    luminance,
    sample_ink_color,
    save_rgba,
    text_on,
    to_hex,
)
from .spec import Background, Element, Spec

CTA_RX = re.compile(r"立即|購買|選購|訂購|落單|下單|了解更多|了解詳情|詳情|搶購|預約|登記|查看|睇睇|領取|換領|參加|Shop\s*Now|Buy\s*Now|Learn\s*More|Order\s*Now", re.I)
DISCLAIMER_RX = re.compile(r"條款|細則|只供|僅供|參考|受條|圖片|©|版權|查詢|熱線|優惠受|推廣|受有關|約束")
DATE_RX = re.compile(r"\d{1,4}\s*[./月]\s*\d{1,2}|\d{1,2}\s*月\s*\d{1,2}\s*日|\d{1,2}[:：]\d{2}|星期|週[一二三四五六日天]|星期[一二三四五六日天]", re.I)
PRICE_RX = re.compile(r"[$¥]\s*\d|\d+(?:\.\d+)?\s*折|半價|買一送一")


def  _text_blocks(lines: list[ocr.Line]) -> list[dict]:
    """One OCR line = one block. The planner re-joins multi-line text."""
    blocks: list[dict] = []
    for ln in lines:
        x0, y0, x1, y1 = ln.box
        text = ln.text.strip()
        if re.match(r"^[sS](?=\d{2,}$)", text):  # OCR often reads a big "$" as "s"
            text = "$" + text[1:]
        blocks.append({"text": text, "box": (x0, y0, x1, y1), "h": float(ln.height), "score": float(ln.score)})
    blocks.sort(key=lambda b: (b["box"][1], b["box"][0]))
    return blocks


def _find_blobs(ink: np.ndarray, w: int, h: int) -> tuple[np.ndarray, list[dict]]:
    """Connected components of closed ink pixels, largest first."""
    k = int(min(max(9, min(w, h) * 0.026), 41)) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    closed = cv2.morphologyEx(ink.astype(np.uint8) * 255, cv2.MORPH_CLOSE, kernel)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(closed, 8)
    blobs: list[dict] = []
    for i in range(1, n):
        x, y, bw, bh, _area = [int(v) for v in stats[i]]
        area_ratio = bw * bh / float(w * h)
        if area_ratio >= 0.0012:
            blobs.append({"label": i, "box": (x, y, x + bw, y + bh), "area_ratio": area_ratio})
    blobs.sort(key=lambda b: -b["area_ratio"])
    return labels, blobs


def _detect_pill(arr: np.ndarray, plate: np.ndarray, box, hp: float) -> Optional[str]:
    """Colour of a solid pill/badge behind a CTA label, if one is present."""
    h, w, _ = arr.shape
    x0, y0, x1, y1 = box
    ex0, ey0 = max(0, int(x0 - 0.85 * hp)), max(0, int(y0 - 0.45 * hp))
    ex1, ey1 = min(w, int(x1 + 0.85 * hp)), min(h, int(y1 + 0.45 * hp))
    crop, ref = arr[ey0:ey1, ex0:ex1], plate[ey0:ey1, ex0:ex1]
    if crop.size == 0:
        return None
    sel = np.sqrt(((crop - ref) ** 2).mean(axis=2)) > 0.10
    if sel.mean() < 0.38:
        return None
    px = crop[sel]
    med = np.median(px, axis=0)
    if float(np.abs(px - med).mean()) > 0.16:
        return None
    return to_hex(med)


def _pill_from_ring(arr: np.ndarray, box, hp: float) -> Optional[str]:
    """Button colour around a CTA label on an artwork backdrop: dominant
    colour of the ring just outside the text box when it is uniform enough."""
    h, w, _ = arr.shape
    x0, y0, x1, y1 = [int(v) for v in box]
    ex0, ey0 = max(0, int(x0 - 0.9 * hp)), max(0, int(y0 - 0.45 * hp))
    ex1, ey1 = min(w, int(x1 + 0.9 * hp)), min(h, int(y1 + 0.45 * hp))
    if ex1 <= ex0 or ey1 <= ey0:
        return None
    m = np.ones((ey1 - ey0, ex1 - ex0), bool)
    m[max(0, y0 - ey0) : min(ey1 - ey0, y1 - ey0), max(0, x0 - ex0) : min(ex1 - ex0, x1 - ex0)] = False
    px = arr[ey0:ey1, ex0:ex1][m].reshape(-1, 3)
    if len(px) < 24:
        return None
    col = _mode_rgb(px)
    if col is None:
        return None
    near = np.linalg.norm(px.astype(np.float32) - col.astype(np.float32), axis=1) < 0.14
    if float(near.mean()) < 0.70:
        return None
    return to_hex(col)


def _dominant_hex(arr: np.ndarray) -> str:
    """Most common quantised colour of the canvas (backdrop for photo posts)."""
    return to_hex(dominant_color(arr)[0])


def _accent_hex(rgba: np.ndarray) -> Optional[str]:
    """Strongest saturated colour of a crop (used for divider / accent rules)."""
    px = rgba.reshape(-1, rgba.shape[-1])[:, :3]
    if px.size == 0:
        return None
    mx = px.max(axis=1)
    mn = px.min(axis=1)
    sat = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    keep = (sat >= 0.45) & (mx >= 0.35)  # pure red/green/blue have mx == 1.0
    if int(keep.sum()) < 8:
        return None
    sel, ss = px[keep], sat[keep]
    top = sel[ss >= np.quantile(ss, 0.60)]
    return to_hex(np.median(top, axis=0))


_LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def _is_cta(text: str) -> bool:
    flat = text.replace("\n", "")
    return bool(CTA_RX.search(flat)) and len(flat) <= 11 and not PRICE_RX.search(flat)


def _price_shape(flat: str) -> bool:
    """True when the line is a price / discount figure rather than a slogan
    that happens to contain a price (e.g. '送$500禮遇' is a headline)."""
    m = re.search(r"[$¥]\s*\d[\d.,]*", flat)
    if not m:
        return False
    head, tail = flat[: m.start()], flat[m.end() :]
    if tail and not re.fullmatch(r"[折起元%]*", tail):
        return False
    return len(head) <= 5 and len(tail) <= 2


def _box_gap(a, b) -> tuple[float, float]:
    dx = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
    return dx, dy


def _union_box(boxes) -> tuple[int, int, int, int]:
    xs0, ys0, xs1, ys1 = zip(*boxes)
    return min(xs0), min(ys0), max(xs1), max(ys1)


def _artwork_texture(arr: np.ndarray, lines: list[ocr.Line], w: int, h: int) -> tuple[float, float]:
    """(share of non-text pixels with local luma texture, share of canvas
    covered by OCR boxes). High texture = photographic / collage artwork;
    low texture = flat or gradient graphic poster."""
    gray = arr @ _LUMA
    mu = cv2.blur(gray, (9, 9))
    var = cv2.blur(gray * gray, (9, 9)) - mu * mu
    std = np.sqrt(np.clip(var, 0.0, None))
    txt = np.zeros((h, w), bool)
    for ln in lines:
        x0, y0, x1, y1 = [int(v) for v in ln.box]
        txt[max(0, y0 - 3) : min(h, y1 + 3), max(0, x0 - 3) : min(w, x1 + 3)] = True
    free = ~txt
    if not free.any():
        return 0.0, float(txt.mean())
    return float((std > 0.04)[free].mean()), float(txt.mean())


def _artwork_heavy(arr: np.ndarray, lines: list[ocr.Line], w: int, h: int) -> bool:
    """Posters whose canvas is dominated by photographic / collage artwork
    rather than a flat or gradient field with small cut-outs. Measured on the
    pixels not covered by OCR boxes: local luma texture must cover a large
    share of the canvas while copy boxes stay small."""
    tex, txt = _artwork_texture(arr, lines, w, h)
    return tex >= 0.25 and txt <= 0.15


def _mode_rgb(px: np.ndarray) -> Optional[np.ndarray]:
    """Dominant colour cluster (12-level RGB histogram mode) of sampled pixels."""
    if len(px) == 0:
        return None
    q = (px * 12).astype(np.int32).clip(0, 11)
    keys = (q[:, 0] * 12 + q[:, 1]) * 12 + q[:, 2]
    vals, counts = np.unique(keys, return_counts=True)
    sel = keys == int(vals[int(np.argmax(counts))])
    return np.median(px[sel], axis=0)


_LOCKUP_CTA_RX = re.compile(r"立即|即刻|馬上|搶購|選購|購買|登記|了解|更多|入手|Shop|Buy|Order|Learn|Discover", re.I)
_NUM_ONLY_RX = re.compile(r"^[\$￥¥\d\s.,%+\-]+$")


def _is_lockup_line(ln: "ocr.Line", w: int, h: int) -> bool:
    """Brand lockup fragments baked into a logo badge (top corners) or tiny
    corner wordmarks stay part of the artwork: they are neither erased nor
    re-typeset, so the logo keeps its original lettering."""
    x0, y0, x1, y1 = [int(v) for v in ln.box]
    hh = y1 - y0
    cx = (x0 + x1) / 2.0 / w
    flat = ln.text.replace("\n", "").strip()
    if not flat or _LOCKUP_CTA_RX.search(flat) or _NUM_ONLY_RX.match(flat):
        return False
    if hh < 0.06 * h and y1 < 0.145 * h and (cx < 0.34 or cx > 0.60):
        return True
    if hh < 0.028 * h and y1 > 0.90 * h and (cx < 0.22 or cx > 0.72) and flat.isascii() and flat == flat.upper() and len(flat) >= 2:
        return True
    return False


def _poly_design(xs, ys, cx, cy, sx, sy):
    u = (xs - cx) / sx
    v = (ys - cy) / sy
    return np.stack([np.ones(len(u)), u, v, u * u, u * v, v * v], axis=1)


def _poly_fit(xs, ys, cols, cx, cy, sx, sy, tau=0.12, iters=5):
    """Robust quadratic surface fit (captures gradients and soft lighting)."""
    A = _poly_design(xs, ys, cx, cy, sx, sy)
    keep = np.ones(len(xs), bool)
    coef = None
    for _ in range(iters):
        if keep.sum() < 18:
            break
        try:
            coef, *_ = np.linalg.lstsq(A[keep], cols[keep], rcond=None)
        except np.linalg.LinAlgError:
            break
        res = np.linalg.norm(cols - A @ coef, axis=1)
        nk = res < tau
        if nk.sum() < 18 or (nk == keep).all():
            break
        keep = nk
    if coef is None:
        return None, 9.0
    rk = np.linalg.norm(cols[keep] - A[keep] @ coef, axis=1)
    return coef, float(np.quantile(rk, 0.85)) if len(rk) else 9.0


def _erase_artwork(arr: np.ndarray, lines: list["ocr.Line"], w: int, h: int):
    """Erase every OCR copy line from a full-bleed artwork.

    Returns (clean_array, info) where info maps each box tuple to
    {"ih", "iw", "color"} - measured ink height / width / colour for
    re-typesetting. Each line box gets a smooth backdrop model (robust
    quadratic surface fitted to its ring); Otsu on the residual separates
    lettering from backdrop, and the mask is inpainted (NS) so gradients and
    photo detail continue underneath the removed glyphs."""
    mask = np.zeros((h, w), bool)
    infos: dict[tuple[int, int, int, int], dict] = {}
    for ln in lines:
        x0, y0, x1, y1 = [int(v) for v in ln.box]
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        if x1 <= x0 or y1 <= y0:
            continue
        hp = y1 - y0
        padx, pady = max(2, int(0.06 * hp)), max(2, int(0.14 * hp))
        ex0, ey0, ex1, ey1 = max(0, x0 - padx), max(0, y0 - pady), min(w, x1 + padx), min(h, y1 + pady)
        rw = max(3, int(0.32 * hp))
        rx0, ry0, rx1, ry1 = max(0, x0 - rw), max(0, y0 - rw), min(w, x1 + rw), min(h, y1 + rw)
        m = np.ones((ry1 - ry0, rx1 - rx0), bool)
        m[max(0, y0 - ry0) : min(ry1 - ry0, y1 - ry0), max(0, x0 - rx0) : min(rx1 - rx0, x1 - rx0)] = False
        yy, xx = np.nonzero(m)
        ring = arr[ry0:ry1, rx0:rx1][m].reshape(-1, 3).astype(np.float64)
        crop = arr[ey0:ey1, ex0:ex1].astype(np.float64)
        km = np.zeros((ey1 - ey0, ex1 - ex0), np.uint8)
        ink_col = None
        ih = iw = 0.0
        if len(ring) >= 18:
            cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
            sx, sy = max(1.0, (x1 - x0) / 2.0), max(1.0, hp / 2.0)
            coef, rq = _poly_fit(xx + rx0, yy + ry0, ring, cx, cy, sx, sy)
            if coef is not None:
                gy, gx = np.mgrid[ey0:ey1, ex0:ex1]
                A = _poly_design(gx.ravel().astype(float), gy.ravel().astype(float), cx, cy, sx, sy)
                pred = np.clip((A @ coef).reshape(crop.shape), 0.0, 1.0)
                d = np.linalg.norm(crop - pred, axis=2)
                du = np.clip(d * 255.0 / 0.8, 0, 255).astype(np.uint8)
                thr, _ = cv2.threshold(du, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                km = (du > thr).astype(np.uint8)
                frac = float(km.mean())
                if frac < 0.005 or frac > 0.85:
                    km = (d > max(0.16, 2.2 * rq + 0.03)).astype(np.uint8)
                kc = max(3, int(hp * 0.04) | 1)
                km = cv2.morphologyEx(km, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc)))
                n, lab, st, _ = cv2.connectedComponentsWithStats(km, 8)
                keep = np.zeros_like(km)
                th_area = max(3, int(hp * 0.015))
                for j in range(1, n):
                    if st[j, cv2.CC_STAT_AREA] >= th_area:
                        keep[lab == j] = 1
                solid = keep.astype(bool)
                if solid.any():
                    sel = crop[solid]
                    ds = d[solid]
                    far_sel = sel[ds > max(0.20, 2.0 * rq)]
                    if len(far_sel) >= 4:
                        sel = far_sel
                    col = _mode_rgb(sel)
                    if col is not None:
                        ink_col = to_hex(col)
                    rows = np.flatnonzero(solid.sum(axis=1) >= 1)
                    cols = np.flatnonzero(solid.sum(axis=0) >= 1)
                    if len(rows) and len(cols):
                        ih = float(rows[-1] - rows[0] + 1)
                        iw = float(cols[-1] - cols[0] + 1)
                k = max(3, int(hp * 0.10) | 1)
                keep = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
                km = keep
        if not km.any():
            km = np.ones((ey1 - ey0, ex1 - ex0), np.uint8)
        mask[ey0:ey1, ex0:ex1] |= km.astype(bool)
        if ink_col is None or ih <= 0:
            inner = arr[y0:y1, x0:x1].reshape(-1, 3)
            if len(inner):
                med = np.median(inner, axis=0)
                dist = np.linalg.norm(inner - med, axis=1)
                far = inner[dist > max(0.20, float(np.quantile(dist, 0.80)))]
                col = _mode_rgb(far) if len(far) >= 4 else None
                ink_col = to_hex(col) if col is not None else "#141414"
            else:
                ink_col = "#141414"
            ih = max(4.0, 0.78 * hp)
            iw = max(4.0, 0.80 * (x1 - x0))
        infos[(x0, y0, x1, y1)] = {"ih": ih, "iw": iw, "color": ink_col}
    clean = arr
    if mask.any():
        bgr = cv2.cvtColor((np.clip(arr, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        bgr = cv2.inpaint(bgr, (mask.astype(np.uint8)) * 255, 6, cv2.INPAINT_NS)
        clean = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return clean, infos


def _find_photo_band(arr: np.ndarray, w: int, h: int) -> Optional[dict]:
    """Locate a large photographic region (full-width top/bottom band or a
    full-height side column) via local edge energy. The region is then
    shrunk to the bounding box of its actual non-backdrop pixels, so sparse
    artwork (skyline lines, gaps between people) is never trimmed away.
    Returns None when the poster has no dominant photo region or is almost
    entirely photo."""
    gray = arr @ _LUMA
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    k = max(3, int(min(w, h) * 0.014)) | 1
    energy = cv2.blur(mag, (k, k))
    m = (energy > 0.08).astype(np.uint8) * 255
    k2 = max(5, int(min(w, h) * 0.03)) | 1
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k2, k2)))
    n, _labels, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    best = None
    for i in range(1, n):
        x, y, bw, bh, area = [int(v) for v in stats[i]]
        ar = bw * bh / float(w * h)
        if ar < 0.15 or ar > 0.92:
            continue
        if bw < 0.85 * w and bh < 0.85 * h:
            continue  # must span one canvas dimension
        if area / float(max(1, bw * bh)) < 0.30:
            continue
        if best is None or ar > best[0]:
            best = (ar, x, y, x + bw, y + bh)
    if best is None:
        return None
    _, x0, y0, x1, y1 = best

    # Backdrop colour of the non-photo area (for edge snapping / refinement).
    outside = np.ones((h, w), bool)
    outside[y0:y1, x0:x1] = False
    if int(outside.sum()) < 0.04 * w * h:
        return None
    info_hex = to_hex(dominant_color(arr[outside])[0])
    info_rgb = np.array(from_hex(info_hex), dtype=np.float32)

    def near(strip) -> float:  # fraction of pixels close to the backdrop colour
        if strip.size == 0:
            return 0.0
        d = np.sqrt(((strip - info_rgb) ** 2).mean(axis=-1))
        return float((d < 0.13).mean())

    # Grow towards a canvas edge when the strip in between is not backdrop
    # (e.g. a smooth sky the edge-energy step skipped over).
    if x0 > 0.03 * w and near(arr[y0:y1, :x0]) < 0.35:
        x0 = 0
    if x1 < 0.97 * w and near(arr[y0:y1, x1:]) < 0.35:
        x1 = w
    if y0 > 0.03 * h and near(arr[:y0, x0:x1]) < 0.35:
        y0 = 0
    if y1 < 0.97 * h and near(arr[y1:, x0:x1]) < 0.35:
        y1 = h
    if x0 <= 0.03 * w:
        x0 = 0
    if x1 >= 0.97 * w:
        x1 = w
    if y0 <= 0.03 * h:
        y0 = 0
    if y1 >= 0.97 * h:
        y1 = h

    diff = np.sqrt(((arr - info_rgb) ** 2).mean(axis=-1))

    # Tighten the candidate to the rows / columns that actually contain
    # non-backdrop pixels. A row-count threshold is used instead of "mostly
    # ink" so thin illustration lines and gaps between heads stay inside.
    ink = diff[y0:y1, x0:x1] >= 0.13
    rmin = max(1, int(0.004 * w))
    cmin = max(1, int(0.004 * h))
    ri = np.flatnonzero(ink.sum(axis=1) >= rmin)
    ci = np.flatnonzero(ink.sum(axis=0) >= cmin)
    if ri.size == 0 or ci.size == 0:
        return None
    x0, x1 = x0 + int(ci[0]), x0 + int(ci[-1]) + 1
    y0, y1 = y0 + int(ri[0]), y0 + int(ri[-1]) + 1

    # Snap boxes that end right at a canvas edge.
    if x0 <= 0.015 * w:
        x0 = 0
    if x1 >= 0.985 * w:
        x1 = w
    if y0 <= 0.015 * h:
        y0 = 0
    if y1 >= 0.985 * h:
        y1 = h

    bw, bh = x1 - x0, y1 - y0
    ar = bw * bh / float(w * h)
    if ar < 0.12 or ar > 0.92:
        return None
    if bw < 0.78 * w and bh < 0.78 * h:
        return None
    if not (0.18 <= bw / max(1, bh) <= 6.0):
        return None
    return {"box": (x0, y0, x1, y1), "area_ratio": round(ar, 4)}


def _overlay_color(arr: np.ndarray, box) -> str:
    """White/black colour for copy printed on top of a photo region: white on
    mid/dark photography, dark only on very bright photography."""
    x0, y0, x1, y1 = box
    crop = arr[max(0, y0):y1, max(0, x0):x1]
    if crop.size == 0:
        return "#ffffff"
    lum = crop @ _LUMA
    return "#ffffff" if float(np.median(lum)) < 0.68 else "#141414"


def _info_graphics(arr: np.ndarray, plate: np.ndarray, w: int, h: int, lines: list[ocr.Line], band_box) -> list[dict]:
    """Logos / icons on the flat info area beside the photo band. Thin
    monochrome strokes (typeset copy) and CTA pills are skipped."""
    bx0, by0, bx1, by1 = band_box
    diff = np.sqrt(((arr - plate) ** 2).mean(axis=2))
    ink = (diff > 0.16).astype(np.uint8) * 255
    ink[max(0, by0 - 3):min(h, by1 + 3), max(0, bx0 - 3):min(w, bx1 + 3)] = 0
    if not ink.any():
        return []
    _labels, blobs = _find_blobs(ink, w, h)
    out: list[dict] = []
    for b in blobs:
        x0, y0, x1, y1 = b["box"]
        bw, bh = x1 - x0, y1 - y0
        if bw < 4 or bh < 4 or b["area_ratio"] < 0.0008 or b["area_ratio"] > 0.12:
            continue
        reg = diff[y0:y1, x0:x1] > 0.16
        fill = float(reg.mean())
        px = arr[y0:y1, x0:x1][reg]
        sat = float((px.max(axis=1) - px.min(axis=1)).mean()) if len(px) else 0.0
        if fill < 0.50 and sat < 0.22:
            continue  # typeset text strokes
        # A block that one OCR line covers completely is typeset copy, even
        # when bold CJK glyphs make the ink fill look dense.
        max_cov = 0.0
        for ln in lines:
            lx0, ly0, lx1, ly1 = ln.box
            iw = max(0, min(x1, lx1) - max(x0, lx0))
            ih = max(0, min(y1, ly1) - max(y0, ly0))
            max_cov = max(max_cov, iw * ih / float(max(1, bw * bh)))
        if max_cov >= 0.80 and fill < 0.78:
            continue
        # A low-saturation blob whose ink lies inside the OCR line boxes is a
        # typeset copy block fused by the closing kernel, not a logo/graphic.
        cov = np.zeros((bh, bw), bool)
        for ln in lines:
            ix0, iy0 = max(x0, ln.box[0]), max(y0, ln.box[1])
            ix1, iy1 = min(x1, ln.box[2]), min(y1, ln.box[3])
            if ix1 > ix0 and iy1 > iy0:
                cov[iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] = True
        covered = float((reg & cov).sum()) / max(1, int(reg.sum()))
        if covered >= 0.85 and float(cov.mean()) >= 0.40 and sat < 0.30:
            continue
        cx, cy = (x0 + x1) / 2 / w, (y0 + y1) / 2 / h
        if not (b["area_ratio"] <= 0.05 or ((cx < 0.38 or cx > 0.62) and (cy < 0.36 or cy > 0.64))):
            continue
        # A CTA background pill is rebuilt from text, not cropped.
        if any(
            CTA_RX.search(ln.text.replace("\n", ""))
            and len(ln.text.replace("\n", "")) <= 11
            and x0 <= (ln.box[0] + ln.box[2]) / 2 <= x1
            and y0 <= (ln.box[1] + ln.box[3]) / 2 <= y1
            for ln in lines
        ):
            continue
        # Attach logo wordmarks inside / directly below the graphic.
        gx0, gy0 = x0 - max(6, int(bh * 0.8)), y0 - max(4, int(bh * 0.45))
        gx1, gy1 = x1 + max(6, int(bh * 0.8)), y1 + max(6, int(bh * 1.1))
        boxes = [(x0, y0, x1, y1)]
        for ln in lines:
            flat = ln.text.replace("\n", "").strip()
            lx0, ly0, lx1, ly1 = ln.box
            # Wordmark lines are sized relative to the emblem (bh), not to the
            # canvas height, so the same lockup groups identically on small
            # raster inputs and large ones.
            if len(flat) > 10 or (ly0 + ly1) / 2 < by0 - 4 or (ly1 - ly0) > max(0.9 * bh, 0.025 * h):
                continue
            if gx0 <= (lx0 + lx1) / 2 <= gx1 and gy0 <= (ly0 + ly1) / 2 <= gy1:
                boxes.append(ln.box)
        ux0, uy0, ux1, uy1 = _union_box(boxes)
        box = (max(0, ux0 - 2), max(0, uy0 - 2), min(w, ux1 + 2), min(h, uy1 + 2))
        out.append(
            {
                "box": box,
                "kind": "logo" if b["area_ratio"] <= 0.06 else "icon",
                "area_ratio": round((box[2] - box[0]) * (box[3] - box[1]) / float(w * h), 4),
            }
        )
    # Merge boxes that describe the same lockup (two emblem tiles of one logo,
    # or a tile and its wordmark). Distinct side-by-side logos do not overlap.
    merged: list[dict] = []
    for g in sorted(out, key=lambda g: -g["area_ratio"]):
        for m in merged:
            a, b = g["box"], m["box"]
            ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
            iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
            small = max(1, min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])))
            if ix * iy / float(small) >= 0.35:
                m["box"] = (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))
                m["area_ratio"] = round((m["box"][2] - m["box"][0]) * (m["box"][3] - m["box"][1]) / float(w * h), 4)
                break
        else:
            merged.append(g)
    merged.sort(key=lambda g: (g["box"][1], g["box"][0]))
    return merged[:4]


def _find_panels(arr: np.ndarray, plate: np.ndarray, w: int, h: int) -> list[dict]:
    """White / cream rounded cards (panels) on a coloured backdrop. They must
    be mostly light, rectangular, not bleed off the canvas and not tiny."""
    lum = arr @ _LUMA
    sat = arr.max(axis=2) - arr.min(axis=2)
    light = (lum > 0.74) & (sat < 0.16)
    m = light.astype(np.uint8) * 255
    k = max(3, int(min(w, h) * 0.016)) | 1
    closed = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(closed, 8)

    panels: list[dict] = []
    panel_mask = np.zeros((h, w), bool)
    for i in range(1, n):
        x, y, bw, bh, area = [int(v) for v in stats[i]]
        ar = bw * bh / float(w * h)
        if ar < 0.045 or ar > 0.60 or bw <= 0 or bh <= 0:
            continue
        if x <= 0.015 * w or y <= 0.015 * h or x + bw >= 0.985 * w or y + bh >= 0.985 * h:
            continue  # photo bands / background bleed touch the canvas edge
        if area / float(bw * bh) < 0.55:
            continue
        reg = labels[y : y + bh, x : x + bw] == i
        if float((light[y : y + bh, x : x + bw] & reg).sum()) / max(1, area) < 0.80:
            continue
        if not (0.45 <= bw / max(1, bh) <= 9):
            continue
        panel_mask |= labels == i
        panels.append({"box": (x, y, x + bw, y + bh), "area_ratio": round(ar, 4)})

    if not panels:
        return panels

    # A badge crossing the card edge (e.g. a round "bag" sticker) is part of
    # the card visually: grow the crop to include it so it is not cut in half.
    diff = np.sqrt(((arr - plate) ** 2).mean(axis=2))
    rest = ((diff > 0.10) & ~panel_mask).astype(np.uint8) * 255
    n2, _lab2, st2, _ = cv2.connectedComponentsWithStats(rest, 8)
    boxes = [list(p["box"]) for p in panels]
    changed = True
    while changed:
        changed = False
        for j in range(1, n2):
            x, y, bw, bh, area = [int(v) for v in st2[j]]
            car = bw * bh / float(w * h)
            if car > 0.05 or car < 0.0008 or bw < 3 or bh < 3:
                continue
            for b in boxes:
                if x < b[2] and x + bw > b[0] and y < b[3] and y + bh > b[1]:
                    nb = [min(b[0], x), min(b[1], y), max(b[2], x + bw), max(b[3], y + bh)]
                    if nb != b:
                        b[:] = nb
                        changed = True
    for p, b in zip(panels, boxes):
        x0, y0, x1, y1 = max(0, b[0] - 1), max(0, b[1] - 1), min(w, b[2] + 1), min(h, b[3] + 1)
        p["box"] = (x0, y0, x1, y1)
        p["area_ratio"] = round((x1 - x0) * (y1 - y0) / float(w * h), 4)
    panels.sort(key=lambda p: (p["box"][1], p["box"][0]))
    return panels


def _find_photos(arr: np.ndarray, plate: np.ndarray, w: int, h: int, lines: list[ocr.Line], panels: list[dict]) -> list[dict]:
    """Largest photographic region on the backdrop (cutout group, pet band,
    product photo). Panels, CTA pills and OCR text are masked out first."""
    diff = np.sqrt(((arr - plate) ** 2).mean(axis=2))
    ink = (diff > 0.12).astype(np.uint8) * 255
    for p in panels:
        x0, y0, x1, y1 = p["box"]
        ink[max(0, y0 - 3) : min(h, y1 + 3), max(0, x0 - 3) : min(w, x1 + 3)] = 0
    for ln in lines:
        x0, y0, x1, y1 = ln.box
        hp = max(6, ln.height)
        if _is_cta(ln.text):
            px, py = int(1.15 * hp), int(0.65 * hp)
        else:
            px, py = max(2, int(0.30 * hp)), max(2, int(0.22 * hp))
        ink[max(0, y0 - py) : min(h, y1 + py), max(0, x0 - px) : min(w, x1 + px)] = 0
    k = max(9, int(min(w, h) * 0.035)) | 1
    closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(closed, 8)
    out: list[dict] = []
    for i in range(1, n):
        x, y, bw, bh, _area = [int(v) for v in stats[i]]
        if bw < 8 or bh < 8:
            continue
        reg = (labels[y : y + bh, x : x + bw] == i) & (diff[y : y + bh, x : x + bw] > 0.12)
        if int(reg.sum()) < 200:
            continue
        # Trim sparse outer rows/columns left over from touching UI elements.
        rows = reg.mean(axis=1)
        cols = reg.mean(axis=0)
        top, bottom = 0, bh - 1
        while top < bottom - 4 and rows[top] < 0.06:
            top += 1
        while bottom > top + 4 and rows[bottom] < 0.06:
            bottom -= 1
        left, right = 0, bw - 1
        while left < right - 4 and cols[left] < 0.06:
            left += 1
        while right > left + 4 and cols[right] < 0.06:
            right -= 1
        x0, y0, x1, y1 = x + left, y + top, x + right + 1, y + bottom + 1
        bw, bh = x1 - x0, y1 - y0
        ar = bw * bh / float(w * h)
        if ar < 0.05 or ar > 0.52:
            continue
        reg = reg[top : bottom + 1, left : right + 1]
        fill = float(reg.mean())
        if fill < 0.28:
            continue
        px = arr[y0:y1, x0:x1][reg]
        if len(px) < 50 or float(px.std(axis=0).mean()) < 0.08:
            continue
        # Feather the silhouette mask so nearby UI (badges, copy) is not baked
        # into the photo asset.
        dk = max(3, int(min(w, h) * 0.010)) | 1
        mask = cv2.dilate(reg.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dk, dk))) > 0
        out.append({"box": (x0, y0, x1, y1), "area_ratio": round(ar, 4), "fill": round(fill, 2), "mask": mask})
    out.sort(key=lambda d: -d["area_ratio"])
    return out[:1]


def _find_lockups(blocks: list[dict], arr: np.ndarray, plate: np.ndarray, w: int, h: int, lines: list[ocr.Line], panels: list[dict], photos: list[dict]) -> list[dict]:
    """Brand lockups: short text fragments grouped in a corner / footer plus
    the emblem beside them, kept as one transparent logo asset."""
    skip = panels + photos

    def inside_media(box) -> bool:
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        return any(m["box"][0] <= cx <= m["box"][2] and m["box"][1] <= cy <= m["box"][3] for m in skip)

    cands: list[dict] = []
    for b in blocks:
        flat = b["text"].replace("\n", "").strip()
        if not flat or len(flat) > 16 or b["h"] < 0.020 * h or b["score"] < 0.78:
            continue
        if _is_cta(flat) or DISCLAIMER_RX.search(flat) or PRICE_RX.search(flat) or DATE_RX.search(flat):
            continue
        cx, cy = (b["box"][0] + b["box"][2]) / 2 / w, (b["box"][1] + b["box"][3]) / 2 / h
        in_zone = (
            (cx > 0.72 and cy < 0.34)
            or (cx > 0.68 and cy > 0.62)
            or (cx > 0.80 and 0.30 <= cy <= 0.72)
            or (0.34 <= cx <= 0.75 and cy > 0.865)
        )
        if not in_zone or inside_media(b["box"]):
            continue
        cands.append(b)
    if not cands:
        return []

    groups: list[list[dict]] = []
    left = list(cands)
    while left:
        grp = [left.pop(0)]
        changed = True
        while changed:
            changed = False
            for o in list(left):
                if any(_box_gap(g["box"], o["box"])[0] < 0.10 * w and _box_gap(g["box"], o["box"])[1] < 0.12 * h for g in grp):
                    grp.append(o)
                    left.remove(o)
                    changed = True
        groups.append(grp)

    diff = np.sqrt(((arr - plate) ** 2).mean(axis=2))
    base = (diff > 0.12).astype(np.uint8) * 255
    for m in skip:
        x0, y0, x1, y1 = m["box"]
        base[max(0, y0 - 2) : min(h, y1 + 2), max(0, x0 - 2) : min(w, x1 + 2)] = 0
    for ln in lines:
        x0, y0, x1, y1 = ln.box
        hp = max(6, ln.height)
        if _is_cta(ln.text):
            px, py = int(1.25 * hp), int(0.75 * hp)
        else:
            px, py = max(2, int(0.28 * hp)), max(2, int(0.20 * hp))
        base[max(0, y0 - py) : min(h, y1 + py), max(0, x0 - px) : min(w, x1 + px)] = 0

    nn, _ll, ss, _ = cv2.connectedComponentsWithStats(base, 8)
    out: list[dict] = []
    for grp in groups:
        tb = [b["box"] for b in grp]
        ux0, uy0, ux1, uy1 = _union_box(tb)
        if (ux1 - ux0) * (uy1 - uy0) > 0.16 * w * h:
            continue
        gh = max(uy1 - uy0, 8)
        # Other text (CTA pill, disclaimer) must not leak into the logo crop.
        other_boxes = []
        for ln in lines:
            lx0, ly0, lx1, ly1 = ln.box
            lcx, lcy = (lx0 + lx1) / 2, (ly0 + ly1) / 2
            if ux0 - 2 <= lcx <= ux1 + 2 and uy0 - 2 <= lcy <= uy1 + 2:
                continue
            hp = max(6, ln.height)
            other_boxes.append((lx0 - 0.45 * hp, ly0 - 0.55 * hp, lx1 + 0.45 * hp, ly1 + 0.55 * hp))
        comp_boxes = list(tb)
        for j in range(1, nn):
            x, y, bw, bh, _area = [int(v) for v in ss[j]]
            if bw * bh > 0.05 * w * h:
                continue
            cx, cy = x + bw / 2, y + bh / 2
            if not (uy0 - 0.18 * gh <= cy <= uy1 + 0.18 * gh):
                continue
            if not (ux0 - 0.8 * gh <= cx <= ux1 + 0.8 * gh):
                continue
            if any(ox0 <= cx <= ox1 and oy0 <= cy <= oy1 for ox0, oy0, ox1, oy1 in other_boxes):
                continue
            comp_boxes.append((x, y, x + bw, y + bh))
        bx0, by0, bx1, by1 = _union_box(comp_boxes)
        bx0, by0 = max(0, bx0 - 2), max(0, by0 - 2)
        bx1, by1 = min(w, bx1 + 2), min(h, by1 + 2)
        if (bx1 - bx0) * (by1 - by0) > 0.20 * w * h:
            continue
        out.append({"box": (bx0, by0, bx1, by1), "ids": {id(b) for b in grp}})
    return out


def _photo_blocks(arr: np.ndarray, w: int, h: int, lines: list[ocr.Line], bg_hex: str) -> list[dict]:
    """Find the large photographic region (model / product band) on photo-like
    posters: >=10% of the canvas, roughly rectangular, visually rich, not
    full-bleed. Returns at most one box."""
    diff = np.sqrt(((arr - np.array(from_hex(bg_hex), dtype=np.float32)) ** 2).mean(axis=2))
    m = (diff > 0.14).astype(np.uint8) * 255
    for ln in lines:
        x0, y0, x1, y1 = ln.box
        pad = max(2, int(0.28 * ln.height))
        m[max(0, y0 - pad) : min(h, y1 + pad), max(0, x0 - pad) : min(w, x1 + pad)] = 0
    k = max(9, int(min(w, h) * 0.05)) | 1
    closed = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(closed, 8)
    raw = m > 0

    def trim(x0: int, y0: int, x1: int, y1: int) -> tuple[int, int, int, int]:
        # Pull edges onto the dense area; closing may glue nearby text onto the photo.
        rows = raw[y0:y1, x0:x1].mean(axis=1) if y1 > y0 else np.zeros(1)
        cols = raw[y0:y1, x0:x1].mean(axis=0) if x1 > x0 else np.zeros(1)
        top, bottom = 0, max(len(rows) - 1, 0)
        while top < bottom - 4 and rows[top] < 0.42:
            top += 1
        while bottom > top + 4 and rows[bottom] < 0.42:
            bottom -= 1
        left, right = 0, max(len(cols) - 1, 0)
        while left < right - 4 and cols[left] < 0.42:
            left += 1
        while right > left + 4 and cols[right] < 0.42:
            right -= 1
        return x0 + left, y0 + top, x0 + right + 1, y0 + bottom + 1

    out: list[dict] = []
    for i in range(1, n):
        x, y, bw, bh, _area = [int(v) for v in stats[i]]
        if bw <= 0 or bh <= 0:
            continue
        x0, y0, x1, y1 = trim(x, y, x + bw, y + bh)
        bw, bh = x1 - x0, y1 - y0
        ar = bw * bh / float(w * h)
        if ar < 0.10 or ar > 0.92 or (bw / w > 0.93 and bh / h > 0.90):
            continue
        region = labels[y0:y1, x0:x1] == i
        if region.mean() < 0.5:
            continue
        px = arr[y0:y1, x0:x1][region & (diff[y0:y1, x0:x1] > 0.14)]
        if len(px) < 50 or float(px.std(axis=0).mean()) < 0.10:
            continue
        out.append({"box": (x0, y0, x1, y1), "area_ratio": round(ar, 4)})
    out.sort(key=lambda d: -d["area_ratio"])
    return out[:1]


def parse(image_path: str | Path, assets_dir: str | Path) -> Spec:
    """Parse one poster image into a Spec; image assets go to assets_dir."""
    assets_dir = Path(assets_dir)
    assets_dir.mkdir(parents=True, exist_ok=True)
    pil = Image.open(image_path).convert("RGB")
    w, h = pil.size
    arr = np.asarray(pil, dtype=np.float32) / 255.0
    legacy_bg, legacy_plate = fit_background(arr)
    ring_bg, ring_plate = fit_backdrop(arr)
    panels = _find_panels(arr, ring_plate, w, h)

    lines = [ln for ln in ocr.recognize(pil) if ln.score >= 0.42]
    lines = [ln for ln in lines if ln.score >= 0.80 or ln.height >= 0.036 * h]
    blocks = _text_blocks(lines)
    blocks = [
        b
        for b in blocks
        if not (b["h"] < 0.030 * h and b["score"] < 0.72)
        and not (len(b["text"].replace("\n", "").strip()) <= 1 and b["h"] < 0.06 * h)
    ]
    # Rasterised brand wordmarks (several stacked uppercase Latin fragments in a
    # corner) read as garbage text: drop the cluster instead of typesetting it.
    zones: dict[str, list[dict]] = {}
    for b in blocks:
        flat = b["text"].replace("\n", "").strip()
        if not flat or not flat.isascii() or flat != flat.upper() or len(flat) > 18 or b["h"] > 0.06 * h:
            continue
        cx, cy = (b["box"][0] + b["box"][2]) / 2 / w, (b["box"][1] + b["box"][3]) / 2 / h
        zone = "bl" if (cx < 0.25 and cy > 0.60) else ("tr" if (cx > 0.60 and cy < 0.26) else ("tl" if (cx < 0.33 and cy < 0.17) else None))
        if zone:
            zones.setdefault(zone, []).append(b)
    drop = {id(b) for items in zones.values() if len(items) >= 2 for b in items}
    blocks = [b for b in blocks if id(b) not in drop]

    # Rich mode is only for branded promo posters: two or more white cards, or
    # one card plus a brand lockup. Decorative frames (e.g. a lone white header
    # strip) stay on the legacy path so full-bleed photo posters are not broken.
    probe_photos: list[dict] = []
    probe_lockups: list[dict] = []
    if panels:
        probe_photos = _find_photos(arr, ring_plate, w, h, lines, panels)
        probe_lockups = _find_lockups(blocks, arr, ring_plate, w, h, lines, panels, probe_photos)
    rich = len(panels) >= 2 or (bool(panels) and bool(probe_lockups))

    # Photo-band mode: real photo region (not regenerated) + info strip on a
    # flat backdrop. Used for portrait/product posters like poster10.
    band = None if rich else _find_photo_band(arr, w, h)
    if band is not None:
        # Only a photo hero with a short caption qualifies; text-heavy graphic
        # blocks (many OCR lines on the "photo") stay on the legacy path.
        bb = band["box"]
        ov_blocks = [
            b
            for b in blocks
            if bb[0] <= (b["box"][0] + b["box"][2]) / 2 <= bb[2] and bb[1] <= (b["box"][1] + b["box"][3]) / 2 <= bb[3]
        ]
        ov_chars = sum(len(b["text"].replace("\n", "").strip()) for b in ov_blocks)
        if len(ov_blocks) > 3 or ov_chars > 48:
            band = None
    photo_mode = band is not None

    # Artwork backdrop mode: posters built around a photo / collage painting
    # covering the canvas (full-bleed product shots, model collages, event
    # artwork). The painting is kept whole as the canvas background with its
    # baked lettering inpainted out, and the copy is re-typeset on top.
    backdrop = False
    art_texture = 0.0
    if not rich and not photo_mode:
        art_texture, art_txt = _artwork_texture(arr, lines, w, h)
        backdrop = legacy_bg.kind == "photo" or (art_texture >= 0.25 and art_txt <= 0.15)

    erase_infos: dict[tuple[int, int, int, int], dict] = {}
    if rich:
        bg, plate = ring_bg, ring_plate
    elif photo_mode:
        bx0, by0, bx1, by1 = band["box"]
        outside = np.ones((h, w), bool)
        outside[by0:by1, bx0:bx1] = False
        info_hex = to_hex(dominant_color(arr[outside])[0])
        bg = Background(kind="flat", color=info_hex)
        plate = np.ones_like(arr) * np.array(from_hex(info_hex), dtype=np.float32).reshape(1, 1, 3)
    elif backdrop:
        # Logo lockups (brand badges in the corners, tiny corner wordmarks)
        # stay untouched in the artwork: neither erased nor re-typeset.
        lock_keys = {tuple(int(v) for v in ln.box) for ln in lines if _is_lockup_line(ln, w, h)}
        lines = [ln for ln in lines if tuple(int(v) for v in ln.box) not in lock_keys]
        blocks = [b for b in blocks if tuple(int(v) for v in b["box"]) not in lock_keys]
        plate, erase_infos = _erase_artwork(arr, lines, w, h)
        bg = Background(kind="photo", color=_dominant_hex(arr), asset="bg_art.png", texture=art_texture)
    else:
        bg, plate = legacy_bg, legacy_plate
    ink = ink_mask(arr, plate, thresh=0.16 if (bg.kind == "photo" and not rich and not photo_mode and not backdrop) else None)

    # --- image blobs --------------------------------------------------------
    photo_blocks: list[dict] = []
    photos: list[dict] = []
    lockups: list[dict] = []
    if rich:
        photos = probe_photos
        lockups = probe_lockups
        drop_ids = {i for lk in lockups for i in lk["ids"]}
        blocks = [b for b in blocks if id(b) not in drop_ids]
        image_blobs = []
        for panel in panels:
            x0, y0, x1, y1 = panel["box"]
            image_blobs.append({"box": panel["box"], "area_ratio": panel["area_ratio"], "etype": "panel", "priority": 1})
        for ph in photos:
            image_blobs.append({"box": ph["box"], "area_ratio": ph["area_ratio"], "etype": "photo", "priority": 1, "mask": ph.get("mask")})
        for lk in lockups:
            x0, y0, x1, y1 = lk["box"]
            image_blobs.append({"box": lk["box"], "area_ratio": round((x1 - x0) * (y1 - y0) / float(w * h), 4), "etype": "logo", "priority": 1})
    elif photo_mode:
        bx0, by0, bx1, by1 = band["box"]
        graphics = _info_graphics(arr, plate, w, h, lines, band["box"])
        # Wordmarks baked into a logo/icon crop must not be re-typeset.
        gboxes = [g["box"] for g in graphics]
        blocks = [
            b
            for b in blocks
            if not any(
                gb[0] - 2 <= (b["box"][0] + b["box"][2]) / 2 <= gb[2] + 2 and gb[1] - 2 <= (b["box"][1] + b["box"][3]) / 2 <= gb[3] + 2
                for gb in gboxes
            )
        ]
        image_blobs = [{"box": band["box"], "area_ratio": band["area_ratio"], "etype": "band", "priority": 1}]
        for g in graphics:
            image_blobs.append({"box": g["box"], "area_ratio": g["area_ratio"], "etype": g["kind"], "priority": 1})
        blobs: list[dict] = []
        labels = None
    elif backdrop:
        # Everything visual already lives in the backdrop artwork asset; no
        # cut-out bitmaps are placed (they would duplicate the painting).
        blobs: list[dict] = []
        labels = None
    elif bg.kind == "photo":
        bg_hex = _dominant_hex(arr)
        photo_blocks = _photo_blocks(arr, w, h, lines, bg_hex)
        blobs: list[dict] = []
        labels = None
        if photo_blocks:
            bg = Background(kind="photo", color=bg_hex)
            plate = np.ones_like(arr) * np.array(from_hex(bg_hex), dtype=np.float32).reshape(1, 1, 3)
            ink = ink_mask(arr, plate, thresh=0.16)
            blobs = [{"box": b["box"], "area_ratio": b["area_ratio"], "photo": True} for b in photo_blocks]
            # Small corner emblems (logos) sitting on the flat copy band.
            if ink.any():
                labels, small = _find_blobs(ink, w, h)
                px0, py0, px1, py1 = photo_blocks[0]["box"]
                for sb in small:
                    bx0, by0, bx1, by1 = sb["box"]
                    if sb["area_ratio"] > 0.06:
                        continue
                    if bx0 >= px0 - 4 and by0 >= py0 - 4 and bx1 <= px1 + 4 and by1 <= py1 + 4:
                        continue  # inside the photo itself
                    if any(
                        CTA_RX.search(ln.text)
                        and len(ln.text.replace("\n", "")) <= 11
                        and bx0 <= (ln.box[0] + ln.box[2]) / 2 <= bx1
                        and by0 <= (ln.box[1] + ln.box[3]) / 2 <= by1
                        for ln in lines
                    ):
                        continue  # CTA button background: rebuilt as a CSS pill
                    cx, cy = (bx0 + bx1) / 2 / w, (by0 + by1) / 2 / h
                    if (cy < 0.24 and (cx < 0.30 or cx > 0.60)) or (cy > 0.80 and (cx < 0.22 or cx > 0.72)):
                        blobs.append(sb)
    else:
        labels, blobs = _find_blobs(ink, w, h) if ink.any() else (None, [])

    ocr_boxes = [ln.box for ln in lines]

    def text_covered(box) -> bool:
        bx0, by0, bx1, by1 = box
        inter = 0.0
        for ox0, oy0, ox1, oy1 in ocr_boxes:
            iw, ih = min(bx1, ox1) - max(bx0, ox0), min(by1, oy1) - max(by0, oy0)
            if iw > 0 and ih > 0:
                inter += iw * ih
        return inter / max(1, (bx1 - bx0) * (by1 - by0)) >= 0.38

    if not rich and not photo_mode:
        image_blobs: list[dict] = []
        for blob in blobs:
            x0, y0, x1, y1 = blob["box"]
            bw, bh = x1 - x0, y1 - y0
            is_photo = bool(blob.get("photo"))
            if not is_photo and int((ink & (labels == blob["label"])).sum()) < 30:
                continue
            if text_covered(blob["box"]):
                continue
            if not is_photo and blob["area_ratio"] >= 0.62:
                continue
            if (bh < 0.022 * h and bw > 0.72 * w) or bh < 0.022 * h or bw < 0.020 * w or (bw < 0.014 * w and bh > 0.65 * h):
                continue  # rules / dividers
            cx, cy = (x0 + x1) / 2 / w, (y0 + y1) / 2 / h
            in_corner = ((cx < 0.30 or cx > 0.60) and cy < 0.24 and blob["area_ratio"] < 0.08) or (
                (cx < 0.22 or cx > 0.75) and cy > 0.80 and blob["area_ratio"] < 0.06
            )
            if is_photo:
                etype, priority = "image", 1
            elif in_corner:
                etype, priority = "logo", 1
            else:
                etype, priority = "image", 1 if blob["area_ratio"] >= 0.03 else 2
            if len(image_blobs) >= 6:
                break
            image_blobs.append(dict(blob, etype=etype, priority=priority))

    # --- extract assets -------------------------------------------------------
    def baked_in_image(box) -> bool:
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        for blob in image_blobs:
            if rich or photo_mode:
                # Photo bboxes are only a loose crop of a silhouette; copy in
                # its empty corners is real top-level text. Panels are opaque.
                if blob["etype"] not in ("panel", "logo", "icon"):
                    continue
            elif blob["etype"] != "logo" and blob["area_ratio"] < 0.03:
                continue
            bx0, by0, bx1, by1 = blob["box"]
            if bx0 <= cx <= bx1 and by0 <= cy <= by1:
                return True
        return False

    elements: list[Element] = []
    for idx, blob in enumerate(image_blobs, start=1):
        x0, y0, x1, y1 = blob["box"]
        if blob["etype"] == "band":
            crop = (np.clip(arr[y0:y1, x0:x1], 0, 1) * 255).astype(np.uint8)
            img = Image.fromarray(crop, "RGB").convert("RGBA")
        elif rich and blob["etype"] == "panel":
            crop = (np.clip(arr[y0:y1, x0:x1], 0, 1) * 255).astype(np.uint8)
            img = Image.fromarray(crop, "RGB").convert("RGBA")
        elif rich and blob["etype"] == "photo":
            crop = np.clip(arr[y0:y1, x0:x1], 0, 1)
            mask = blob.get("mask")
            if mask is not None and mask.shape == crop.shape[:2]:
                alpha = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 0.8)
                alpha = np.clip(alpha * 1.12, 0, 1)
                rgba = np.concatenate([crop, alpha[..., None]], axis=2)
                img = Image.fromarray((np.clip(rgba, 0, 1) * 255).astype(np.uint8), "RGBA")
            else:
                img = Image.fromarray((crop * 255).astype(np.uint8), "RGB").convert("RGBA")
        elif rich and blob["etype"] == "logo":
            img = cutout_rgba(arr, plate, (x0, y0, x1, y1))
        elif photo_mode and blob["etype"] == "logo":
            # Logo sits on the flat info strip: keep an opaque crop so white
            # lettering inside the mark stays intact.
            crop = (np.clip(arr[y0:y1, x0:x1], 0, 1) * 255).astype(np.uint8)
            img = Image.fromarray(crop, "RGB").convert("RGBA")
        elif photo_mode and blob["etype"] == "icon":
            img = cutout_rgba(arr, plate, (x0, y0, x1, y1))
        elif blob.get("photo"):
            # Crop out CTA buttons baked into the photo: the pill is rebuilt in CSS.
            ctas = []
            for ln in lines:
                flat = ln.text.replace("\n", "")
                if not CTA_RX.search(flat) or len(flat) > 11:
                    continue
                lx0, ly0, lx1, ly1 = ln.box
                if x0 <= (lx0 + lx1) / 2 <= x1 and y0 <= (ly0 + ly1) / 2 <= y1:
                    hp = max(6, ln.height)
                    ctas.append((max(x0, int(lx0 - hp)), max(y0, int(ly0 - 0.65 * hp)), min(x1, int(lx1 + hp)), min(y1, int(ly1 + 0.65 * hp))))
            if ctas and all(b[1] >= y0 + 0.55 * (y1 - y0) for b in ctas):
                y1 = max(y0 + int((y1 - y0) * 0.62), min(b[1] for b in ctas) - 2)
                crop = (np.clip(arr[y0:y1, x0:x1], 0, 1) * 255).astype(np.uint8)
            else:
                crop = (np.clip(arr[y0:y1, x0:x1], 0, 1) * 255).astype(np.uint8)
                if ctas:
                    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
                    for ex0, ey0, ex1, ey1 in ctas:
                        mask[ey0 - y0 : ey1 - y0, ex0 - x0 : ex1 - x0] = 255
                    bgr = cv2.inpaint(cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), mask, 5, cv2.INPAINT_TELEA)
                    crop = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(crop, "RGB").convert("RGBA")
        else:
            img = cutout_rgba(arr, plate, (x0, y0, x1, y1))
        fname = f"img{idx}.png"
        sw, sh = save_rgba(img, assets_dir / fname)
        el_style: dict = {"area_ratio": round(blob["area_ratio"], 4)}
        if blob["etype"] == "logo":
            _rgba = np.asarray(img.convert("RGBA"), dtype=np.float32) / 255.0
            _alpha = _rgba[..., 3] > 0.5
            _accent = _accent_hex(_rgba[_alpha] if _alpha.any() else _rgba)
            if _accent:
                el_style["accent"] = _accent
        elements.append(
            Element(
                type=blob["etype"],
                bbox=(x0 / w, y0 / h, x1 / w, y1 / h),
                priority=blob["priority"],
                asset=fname,
                aspect=round(sw / sh, 4) if sh else 1.0,
                style=el_style,
            )
        )

    # --- classify text lines --------------------------------------------------
    def looks_cta(text: str) -> bool:
        flat = text.replace("\n", "")
        return bool(CTA_RX.search(flat)) and len(flat) <= 11 and not PRICE_RX.search(flat)

    # Text printed on top of the photo band is kept as overlay copy (only
    # re-typeset when the target crop hides the baked lettering).
    bx0, by0, bx1, by1 = band["box"] if photo_mode else (0, 0, 0, 0)

    def in_band(box) -> bool:
        if not photo_mode:
            return False
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        return bx0 <= cx <= bx1 and by0 <= cy <= by1

    # Legacy path re-typesets CTA text baked into a photo as a CSS pill; rich
    # cards and photo bands keep their bitmap as-is, so baked copy is not
    # duplicated.
    text_blocks = [
        b
        for b in blocks
        if (not baked_in_image(b["box"]) or (looks_cta(b["text"]) and not rich)) and not in_band(b["box"])
    ]
    maxh = max((b["h"] for b in text_blocks), default=1.0)

    candidates: list[dict] = []
    for b in text_blocks:
        x0, y0, x1, y1 = b["box"]
        hp, text = b["h"], b["text"].strip()
        flat = text.replace("\n", "")
        cx, cy = (x0 + x1) / 2 / w, (y0 + y1) / 2 / h
        if not flat:
            continue
        pill = None
        if (
            (hp <= max(11 * h / 435, 0.026 * h) and cy > 0.74)
            or (DISCLAIMER_RX.search(flat) and hp <= 0.06 * h and cy > 0.55)
            or (b["score"] < 0.66 and cy > 0.88 and hp < 0.035 * h)
        ):
            role, priority = "disclaimer", 3
        elif looks_cta(flat):
            role, priority = "cta", 1
            pill = _pill_from_ring(arr, b["box"], hp) if backdrop else _detect_pill(arr, plate, b["box"], hp)
        elif PRICE_RX.search(flat) and len(flat) <= 10 and _price_shape(flat):
            role, priority = "price", 1
        elif DATE_RX.search(flat) and len(flat) <= 24 and hp <= 0.7 * maxh:
            role, priority = "date", 2
        else:
            ratio = hp / maxh
            if cy < 0.17 and cx < 0.34 and len(flat) <= 18 and ratio < 0.76:
                role, priority = "brand", 2
            elif ratio >= 0.80:
                role, priority = "headline", 1
            elif ratio >= 0.58:
                role, priority = "subhead", 1
            elif ratio >= 0.42:
                role, priority = "subhead", 2
            elif cy > 0.86:
                role, priority = "disclaimer", 3
            else:
                role, priority = "body", 2

        if rich and pill is None and role in ("subhead", "headline", "brand") and len(flat) <= 6 and hp >= 0.02 * h:
            pill = _detect_pill(arr, plate, b["box"], hp)

        if backdrop:
            info = erase_infos.get((int(x0), int(y0), int(x1), int(y1)))
            if info is not None:
                color = info["color"]
                hpx = max(float(hp) * 0.70, min(1.05 * float(info["ih"]), 0.92 * float(hp)))
                bold_est = True
            else:
                color = sample_ink_color(arr, (x0, y0, x1, y1)) or text_on(bg.color)
                hpx, bold_est = float(hp), False
        else:
            color = sample_ink_color(arr, (x0, y0, x1, y1)) or text_on(bg.color)
            hpx, bold_est = float(hp), False
        density = float(ink[y0:y1, x0:x1].mean())
        style = {"color": color, "bold": bold_est or density > 0.30, "hpx": round(hpx, 1)}
        if pill:
            style["pill"] = pill
            if abs(luminance(color) - luminance(pill)) < 0.16:
                style["color"] = text_on(pill)
        candidates.append({"role": role, "priority": priority, "block": b, "text": text, "style": style})

    if backdrop:
        # A standalone currency glyph next to its number ('$' + '199') is one
        # price: merge it so layouts never typeset '$' and '199' separately.
        for ln in lines:
            sym = ln.text.strip()
            if sym not in ("$", "￥", "¥"):
                continue
            bx = tuple(int(v) for v in ln.box)
            hp_c = float(bx[3] - bx[1])
            for o in candidates:
                if o.get("drop"):
                    continue
                ox = o["block"]["box"]
                if not re.fullmatch(r"\d[\d.,]*", o["text"].replace("\n", "").strip()):
                    continue
                if min(bx[3], ox[3]) - max(bx[1], ox[1]) < 0.4 * hp_c:
                    continue
                if max(bx[0], ox[0]) - min(bx[2], ox[2]) > 0.9 * hp_c:
                    continue
                if ox[0] < bx[0] - 0.25 * hp_c:
                    continue
                o["text"] = sym + o["text"].strip()
                o["role"], o["priority"] = "price", 1
                o["block"] = dict(o["block"], box=(min(bx[0], ox[0]), min(bx[1], ox[1]), max(bx[2], ox[2]), max(bx[3], ox[3])), h=max(o["block"]["h"], hp_c))
                break

    else:
        # Cap noisy roles so the layout stays readable. Artwork backdrops keep
        # every line (the painting is text-free, all copy is re-typeset).
        headlines = sorted([c for c in candidates if c["role"] == "headline"], key=lambda c: -c["block"]["h"])
        for extra in headlines[3:]:
            extra["role"], extra["priority"] = "subhead", 2
        for idx, c in enumerate(sorted([c for c in candidates if c["role"] == "subhead"], key=lambda c: -c["block"]["h"])):
            if idx >= 3:
                c["priority"] = 3
            elif idx >= 2 and c["priority"] == 1:
                c["priority"] = 2

        def cap(role: str, limit: int, key) -> None:
            grp = [c for c in candidates if c["role"] == role]
            if len(grp) > limit:
                grp.sort(key=key)
                for c in grp[limit:]:
                    c["drop"] = True

        cap("brand", 1, lambda c: c["block"]["box"][1] + c["block"]["box"][0])
        cap("headline", 3, lambda c: -c["block"]["h"])
        cap("subhead", 3, lambda c: -c["block"]["h"])
        cap("body", 2, lambda c: -(c["block"]["box"][2] - c["block"]["box"][0]))
        cap("price", 2, lambda c: -c["block"]["h"])
        cap("date", 1, lambda c: -c["block"]["h"])
        cap("disclaimer", 1, lambda c: -(c["block"]["box"][2] - c["block"]["box"][0]))
        cap("cta", 1, lambda c: -c["block"]["h"])

    for c in candidates:
        if c.get("drop"):
            continue
        x0, y0, x1, y1 = c["block"]["box"]
        elements.append(
            Element(
                type=c["role"],
                text=c["text"],
                bbox=(x0 / w, y0 / h, x1 / w, y1 / h),
                priority=c["priority"],
                style=c["style"],
            )
        )

    if photo_mode:
        # Only confident OCR lines printed over the photo become overlay copy;
        # low-score readings inside the artwork (signs, barcode-like windows)
        # are illustration detail, not typography.
        ov = sorted(
            [b for b in blocks if in_band(b["box"]) and b["text"].strip() and b["score"] >= 0.75],
            key=lambda b: (b["box"][1], b["box"][0]),
        )
        if ov:
            ux0, uy0, ux1, uy1 = _union_box([b["box"] for b in ov])
            text = "\n".join(b["text"].replace("\n", " ").strip() for b in ov)
            elements.append(
                Element(
                    type="overlay",
                    text=text,
                    bbox=(ux0 / w, uy0 / h, ux1 / w, uy1 / h),
                    priority=1,
                    style={"color": _overlay_color(arr, band["box"]), "hpx": round(uy1 - uy0, 1)},
                )
            )

    if backdrop:
        art = Image.fromarray((np.clip(plate, 0, 1) * 255).astype(np.uint8), "RGB")
        if max(art.size) > 1600:
            s = 1600 / max(art.size)
            art = art.resize((max(1, int(art.width * s)), max(1, int(art.height * s))), Image.LANCZOS)
        art.save(assets_dir / bg.asset, "PNG", optimize=True)

    palette = extract_palette(arr, plate) or [bg.color]
    if rich:
        note = f"rich: {len(panels)} panel(s), {len(photos)} photo(s)"
        if lockups:
            note += f", {len(lockups)} logo(s)"
    elif photo_mode:
        n_logo = sum(1 for g in graphics if g["kind"] == "logo")
        n_icon = sum(1 for g in graphics if g["kind"] == "icon")
        note = f"photo band {int(band['area_ratio'] * 100)}% + {n_logo} logo(s)"
        if n_icon:
            note += f" + {n_icon} icon(s)"
        if any(e.type == "overlay" for e in elements):
            note += " + overlay copy"
    else:
        if backdrop:
            note = "artwork backdrop: painting kept, copy re-typeset"
        else:
            note = "photo region kept" if photo_blocks else ("photo background: text only" if bg.kind == "photo" else "")
    return Spec(width=w, height=h, background=bg, elements=elements, palette=palette, note=note)
