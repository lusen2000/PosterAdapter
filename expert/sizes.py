"""The 8 supported ad sizes and their layout families."""
from __future__ import annotations

SIZES: dict[str, tuple[int, int]] = {
    "1240x280": (1240, 280),
    "1170x435": (1170, 435),
    "750x422": (750, 422),
    "728x90": (728, 90),
    "720x300": (720, 300),
    "510x681": (510, 681),
    "300x600": (300, 600),
    "300x250": (300, 250),
}
ORDER = list(SIZES)


def family_of(w: int, h: int) -> str:
    """Layout family by aspect ratio: strip / banner / square / tall."""
    aspect = w / h
    if aspect >= 3.4:
        return "strip"
    if aspect >= 1.55:
        return "banner"
    if aspect >= 1.05:
        return "square"
    return "tall"


def match_size(w: int, h: int, tolerance: float = 0.06) -> str | None:
    """Closest supported size key if the aspect ratio is within tolerance."""
    for key, (kw, kh) in SIZES.items():
        if (kw, kh) == (w, h):
            return key
    aspect = w / h
    best_key, best_err = None, 1.0
    for key, (kw, kh) in SIZES.items():
        err = abs(aspect - kw / kh) / (kw / kh)
        if err < best_err:
            best_key, best_err = key, err
    return best_key if best_key and best_err <= tolerance else None
