"""RapidOCR (PP-OCR) wrapper: pads extreme aspect ratios and maps boxes back."""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from PIL import Image

_engine = None


@dataclass
class Line:
    text: str
    score: float
    box: tuple[int, int, int, int]  # x0, y0, x1, y1 in source pixels
    height: int


def _get_engine():
    global _engine
    if _engine is None:
        for name in ("RapidOCR", "rapidocr"):
            logging.getLogger(name).setLevel(logging.ERROR)
        from rapidocr import RapidOCR

        _engine = RapidOCR()
    return _engine


def recognize(img: Image.Image, max_side: int = 1280) -> list[Line]:
    """Run OCR on an RGB image; coordinates are in the original image pixels."""
    engine = _get_engine()
    rgb = np.asarray(img.convert("RGB"))
    h, w = rgb.shape[:2]
    canvas = rgb
    aspect = w / h
    # Very wide / tall inputs confuse the detector: pad with the border colour.
    if aspect > 2.6:
        border = np.concatenate([rgb[0], rgb[-1]], axis=0)
        fill = tuple(int(v) for v in np.median(border, axis=0))
        pad = int(round(w / 2.6)) - h
        canvas = np.full((h + pad, w, 3), fill, dtype=np.uint8)
        canvas[:h] = rgb
    elif aspect < 0.42:
        border = np.concatenate([rgb[:, 0], rgb[:, -1]], axis=0)
        fill = tuple(int(v) for v in np.median(border, axis=0))
        pad = int(round(h / 2.2)) - w
        canvas = np.full((h, w + pad, 3), fill, dtype=np.uint8)
        canvas[:, :w] = rgb

    scale = min(3.0, max(1.0, max_side / max(canvas.shape[:2])))
    if scale != 1.0:
        size = (int(round(canvas.shape[1] * scale)), int(round(canvas.shape[0] * scale)))
        canvas = np.asarray(Image.fromarray(canvas).resize(size, Image.LANCZOS))

    out = engine(canvas)
    lines: list[Line] = []
    txts, boxes, scores = getattr(out, "txts", None), getattr(out, "boxes", None), getattr(out, "scores", None)
    if txts is None or boxes is None:
        return lines
    for box, text, score in zip(boxes, txts, scores):
        text = str(text).strip()
        if not text:
            continue
        pts = np.asarray(box, dtype=float).reshape(-1, 2) / scale
        x0, y0 = pts.min(axis=0)
        x1, y1 = pts.max(axis=0)
        x0, x1 = max(0, int(round(x0))), min(w, int(round(x1)))
        y0, y1 = max(0, int(round(y0))), min(h, int(round(y1)))
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        lines.append(Line(text=text, score=float(score), box=(x0, y0, x1, y1), height=y1 - y0))
    lines.sort(key=lambda ln: (ln.box[1], ln.box[0]))
    return lines
