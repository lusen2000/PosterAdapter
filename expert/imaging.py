"""Image analysis: background fitting, ink mask, cutouts, colour sampling."""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
from PIL import Image

from .spec import Background

LUM = np.array([0.2126, 0.7152, 0.0722])


def to_hex(rgb) -> str:
    r, g, b = [int(round(float(np.clip(c, 0.0, 1.0)) * 255)) for c in rgb[:3]]
    return f"#{r:02x}{g:02x}{b:02x}"


def from_hex(value: str) -> Optional[tuple[float, float, float]]:
    if not isinstance(value, str):
        return None
    s = value.strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) != 6:
        return None
    try:
        return tuple(int(s[i : i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore[return-value]
    except ValueError:
        return None


def is_hex(value) -> bool:
    return from_hex(value) is not None


def _lin(c: float) -> float:
    return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4


def luminance(color) -> float:
    rgb = from_hex(color) if isinstance(color, str) else color
    if rgb is None:
        return 0.5
    r, g, b = (_lin(float(c)) for c in rgb[:3])
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast_ratio(a: str, b: str) -> float:
    la, lb = luminance(a), luminance(b)
    return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)


def text_on(bg: str) -> str:
    return "#ffffff" if luminance(bg) < 0.5 else "#141414"


# ------------------------------------------------------------- background fit
def _ring_luminance_slope(arr: np.ndarray) -> tuple[float, float, float]:
    """Luminance slope (dx, dy) fitted on the border ring, plus inlier fraction.
    The ring is mostly clean background, so it pins the gradient direction."""
    h, w, _ = arr.shape
    bw = int(min(max(round(min(h, w) * 0.012), 2), 10))
    ys, xs = np.mgrid[0:h, 0:w]
    ring = (xs < bw) | (xs >= w - bw) | (ys < bw) | (ys >= h - bw)
    lum = (arr @ LUM)[ring].astype(np.float64)
    A = np.stack([np.ones(int(ring.sum())), xs[ring] / max(w - 1, 1), ys[ring] / max(h - 1, 1)], axis=1)
    mask = np.ones(len(lum), dtype=bool)
    coef = np.zeros(3)
    for _ in range(6):
        if mask.sum() < 24:
            break
        coef, *_ = np.linalg.lstsq(A[mask], lum[mask], rcond=None)
        err = np.abs(lum - A @ coef)
        thr = max(0.02, float(np.quantile(err[mask], 0.75)))
        new = err < thr
        if new.sum() < 0.35 * len(lum) or float((new == mask).mean()) > 0.999:
            break
        mask = new
    return float(coef[1]), float(coef[2]), float(mask.mean())


def fit_background(arr: np.ndarray) -> tuple[Background, np.ndarray]:
    """Fit a flat or linear-gradient model to the canvas (robust trimmed least
    squares over all pixels). Graphics/text become outliers; if the residual is
    still large the poster is treated as 'photo' and its dominant colour is
    used as a flat backdrop. Returns the Background and a background plate."""
    h, w, _ = arr.shape
    step = max(1, int(math.sqrt(h * w / 36000.0)))
    ys, xs = np.mgrid[0:h:step, 0:w:step]
    px = arr[0:h:step, 0:w:step].reshape(-1, 3).astype(np.float64)
    A = np.stack([np.ones(len(px)), xs.reshape(-1) / max(w - 1, 1), ys.reshape(-1) / max(h - 1, 1)], axis=1)

    mask = np.ones(len(px), dtype=bool)
    coef = np.zeros((3, 3))
    for _ in range(10):
        if mask.sum() < 24:
            break
        coef, *_ = np.linalg.lstsq(A[mask], px[mask], rcond=None)
        err = np.abs(px - A @ coef).max(axis=1)
        new = err < max(0.03, float(np.quantile(err, 0.60)))
        if new.sum() < 0.22 * len(px) or float((new == mask).mean()) > 0.995:
            break
        mask = new
    err = np.abs(px - A @ coef).max(axis=1)
    mask = err < max(0.09, float(np.quantile(err, 0.55)))
    res = float(np.abs(px[mask] - (A @ coef)[mask]).mean()) if mask.any() else 1.0
    med_err = float(np.median(err))


    bg = Background()
    if res > 0.065 or med_err > 0.14:
        bg.kind = "photo"
        bg.color = to_hex(np.median(px, axis=0))
        plate = np.ones_like(arr) * np.array(from_hex(bg.color), dtype=np.float32).reshape(1, 1, 3)
        # breakpoint()
        # Image.fromarray((plate*255).astype(np.uint8)).save("bg_plate.png")
        return bg, plate

    corners = np.array([[1, 0, 0], [1, 1, 0], [1, 0, 1], [1, 1, 1]], dtype=np.float64) @ coef
    grad_range = float((corners.max(axis=0) - corners.min(axis=0)).max())
    if grad_range >= 0.075:
        lum = corners @ LUM
        vec = corners[int(np.argmax(lum))] - corners[int(np.argmin(lum))]
        proj = corners @ vec
        c0, c1 = corners[int(np.argmin(proj))], corners[int(np.argmax(proj))]
        dx, dy = float(coef[:, 1] @ LUM), float(coef[:, 2] @ LUM)
        # Favour the border-ring gradient if its direction agrees with the fit.
        rdx, rdy, rfrac = _ring_luminance_slope(arr)
        if rfrac >= 0.75 and (abs(rdx) + abs(rdy)) > 1e-4 and (rdx * dx + rdy * dy) > 0:
            dx, dy = rdx, rdy
        angle = math.degrees(math.atan2(dx, -dy)) % 360.0 if (abs(dx) + abs(dy)) > 1e-6 else 90.0
        bg.kind = "gradient"
        bg.grad_from, bg.grad_to = to_hex(c0), to_hex(c1)
        bg.angle = round(float(angle), 1)
        bg.color = to_hex((c0 + c1) * 0.5)
        gx = (np.arange(w) / max(w - 1, 1)).reshape(1, w)
        gy = (np.arange(h) / max(h - 1, 1)).reshape(h, 1)
        plate = np.clip(coef[0] + gx[..., None] * coef[1] + gy[..., None] * coef[2], 0, 1).astype(np.float32)
    else:
        bg.kind = "flat"
        bg.color = to_hex(np.median(px[mask], axis=0))
        plate = np.ones_like(arr) * np.array(from_hex(bg.color), dtype=np.float32).reshape(1, 1, 3)

    return bg, plate


def dominant_color(arr: np.ndarray, bins: int = 16) -> tuple[np.ndarray, float]:
    """Dominant quantised colour of an array of RGB pixels + its share."""
    px = arr.reshape(-1, 3).astype(np.float64)
    if len(px) > 80000:
        px = px[:: len(px) // 80000 + 1]
    q = (px * bins).astype(np.int32).clip(0, bins - 1)
    keys = (q[:, 0] * bins + q[:, 1]) * bins + q[:, 2]
    vals, counts = np.unique(keys, return_counts=True)
    top = int(vals[int(np.argmax(counts))])
    q0, q1, q2 = top // (bins * bins), (top // bins) % bins, top % bins
    sel = (np.abs(q[:, 0] - q0) <= 1) & (np.abs(q[:, 1] - q1) <= 1) & (np.abs(q[:, 2] - q2) <= 1)
    return np.median(px[sel], axis=0) if sel.any() else np.median(px, axis=0), float(counts.max()) / len(px)


def fit_backdrop(arr: np.ndarray) -> tuple[Background, np.ndarray]:
    """Background model from the canvas border ring only, ignoring photos and
    cards in the middle. Flat fields win when the ring is dominated by one
    colour; a linear gradient is used only when the ring has no dominant tone
    and the fitted plane stays inside a sane colour range."""
    h, w, _ = arr.shape
    t = int(min(max(round(min(w, h) * 0.018), 2), 10))
    ys, xs = np.mgrid[0:h, 0:w]
    ring = (xs < t) | (xs >= w - t) | (ys < t) | (ys >= h - t)
    px = arr[ring].astype(np.float64)
    dom, frac = dominant_color(px)
    bg = Background(kind="flat", color=to_hex(dom))
    plate = np.ones_like(arr) * dom.astype(np.float32).reshape(1, 1, 3)

    if frac < 0.45 and len(px) >= 40:
        A = np.stack([np.ones(len(px)), xs[ring] / max(w - 1, 1), ys[ring] / max(h - 1, 1)], axis=1)
        mask = np.ones(len(px), dtype=bool)
        coef = np.zeros((3, 3))
        for _ in range(8):
            if mask.sum() < 30:
                break
            coef, *_ = np.linalg.lstsq(A[mask], px[mask], rcond=None)
            err = np.abs(px - A @ coef).max(axis=1)
            new = err < max(0.03, float(np.quantile(err, 0.60)))
            if new.sum() < 0.35 * len(px) or float((new == mask).mean()) > 0.995:
                break
            mask = new
        corners = np.array([[1, 0, 0], [1, 1, 0], [1, 0, 1], [1, 1, 1]], dtype=np.float64) @ coef
        gr = float((corners.max(axis=0) - corners.min(axis=0)).max())
        res = float(np.abs(px[mask] - (A @ coef)[mask]).mean()) if mask.any() else 1.0
        if 0.075 <= gr <= 0.42 and res < 0.04 and corners.min() > -0.03 and corners.max() < 1.03:
            lum = corners @ LUM
            gx = (np.arange(w) / max(w - 1, 1)).reshape(1, w)
            gy = (np.arange(h) / max(h - 1, 1)).reshape(h, 1)
            bg.kind = "gradient"
            bg.grad_from = to_hex(corners[int(np.argmin(lum))])
            bg.grad_to = to_hex(corners[int(np.argmax(lum))])
            bg.color = to_hex(corners.mean(axis=0))
            plate = np.clip(coef[0] + gx[..., None] * coef[1] + gy[..., None] * coef[2], 0, 1).astype(np.float32)
    return bg, plate


# ------------------------------------------------------------- asset cutouts
def ink_mask(arr: np.ndarray, plate: np.ndarray, thresh: Optional[float] = None) -> np.ndarray:
    """Pixels that differ from the background plate; adaptive threshold keeps
    slightly non-uniform backdrops from flooding the mask."""
    diff = np.sqrt(((arr - plate) ** 2).mean(axis=2))
    if thresh is None:
        flat = diff.reshape(-1)
        if flat.size > 200000:
            flat = flat[:: flat.size // 200000 + 1]
        thresh = max(0.075, min(0.20, float(np.quantile(flat, 0.72)) * 1.25 + 0.015))
    return diff > thresh


def cutout_rgba(arr: np.ndarray, plate: np.ndarray, box: tuple[int, int, int, int]) -> Image.Image:
    """Crop an ink blob with soft alpha against the background plate."""
    h, w, _ = arr.shape
    x0, y0, x1, y1 = max(0, box[0] - 4), max(0, box[1] - 4), min(w, box[2] + 4), min(h, box[3] + 4)
    crop = arr[y0:y1, x0:x1]
    dist = np.sqrt(((crop - plate[y0:y1, x0:x1]) ** 2).mean(axis=2))
    alpha = np.clip((dist - 0.055) / (0.16 - 0.055), 0, 1)
    rgba = np.concatenate([crop, alpha[..., None]], axis=2)
    img = Image.fromarray((np.clip(rgba, 0, 1) * 255).astype(np.uint8), "RGBA")
    bbox = img.getbbox()
    return img.crop(bbox) if bbox else img


def save_rgba(img: Image.Image, path, max_side: int = 1400) -> tuple[int, int]:
    w, h = img.size
    if max(w, h) > max_side:
        s = max_side / max(w, h)
        img = img.resize((max(1, int(w * s)), max(1, int(h * s))), Image.LANCZOS)
    img.save(path, "PNG", optimize=True)
    return img.size


def _dominant(px: np.ndarray) -> np.ndarray:
    """Dominant colour of a set of pixels (16-level histogram mode)."""
    q = (px * 16).astype(np.int32).clip(0, 15)
    keys = (q[:, 0] * 16 + q[:, 1]) * 16 + q[:, 2]
    vals, counts = np.unique(keys, return_counts=True)
    top = int(vals[int(np.argmax(counts))])
    q0, q1, q2 = top // 256, (top // 16) % 16, top % 16
    sel = (np.abs(q[:, 0] - q0) <= 1) & (np.abs(q[:, 1] - q1) <= 1) & (np.abs(q[:, 2] - q2) <= 1)
    return np.median(px[sel], axis=0) if sel.any() else np.median(px, axis=0)


def sample_ink_color(arr: np.ndarray, box: tuple[int, int, int, int]) -> Optional[str]:
    """Text colour inside a box: dominant colour of pixels distinct from the
    box's local dominant (the plate/pill behind the text)."""
    h, w, _ = arr.shape
    x0, y0, x1, y1 = max(0, box[0]), max(0, box[1]), min(w, box[2]), min(h, box[3])
    if x1 <= x0 or y1 <= y0:
        return None
    crop = arr[y0:y1, x0:x1].reshape(-1, 3).astype(np.float64)
    if len(crop) > 20000:
        crop = crop[:: len(crop) // 20000 + 1]
    ink = crop[np.abs(crop - _dominant(crop)).max(axis=1) > 0.20]
    return to_hex(_dominant(ink)) if len(ink) >= 4 else None


def extract_palette(arr: np.ndarray, plate: np.ndarray, limit: int = 4) -> list[str]:
    """A few saturated accent colours from ink pixels (used for CTA / accents)."""
    px = arr[np.sqrt(((arr - plate) ** 2).mean(axis=2)) > 0.18]
    if len(px) < 20:
        return []
    if len(px) > 60000:
        px = px[:: len(px) // 60000 + 1]
    q = (px * 7).astype(np.int32).clip(0, 7)
    keys = q[:, 0] * 64 + q[:, 1] * 8 + q[:, 2]
    vals, counts = np.unique(keys, return_counts=True)
    out: list[str] = []
    for idx in np.argsort(-counts)[:24]:
        col = px[keys == vals[idx]].mean(axis=0)
        if float(col.max() - col.min()) < 0.12:  # skip greys
            continue
        out.append(to_hex(col))
        if len(out) >= limit:
            break
    return out
