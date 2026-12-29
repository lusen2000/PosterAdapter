"""Layout planner: Spec + target size -> template context.

Layout is a deterministic function of element roles, priorities and the target
ratio family, so output is reproducible and needs no model calls.
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Optional

from .imaging import contrast_ratio, from_hex, is_hex, luminance, text_on, to_hex
from .sizes import SIZES, family_of
from .spec import Element, Spec


def _area(e: Element) -> float:
    return max(0.0, (e.bbox[2] - e.bbox[0]) * (e.bbox[3] - e.bbox[1]))


def _center(e: Element) -> tuple[float, float]:
    return (e.bbox[0] + e.bbox[2]) / 2.0, (e.bbox[1] + e.bbox[3]) / 2.0


def _mix(hex_a: str, hex_b: str, t: float) -> str:
    a, b = from_hex(hex_a), from_hex(hex_b)
    if not a or not b:
        return hex_a
    return to_hex([a[i] * (1 - t) + b[i] * t for i in range(3)])


def _readable(color: Optional[str], bg_colors: list[str], mid_bg: str, min_ratio: float = 2.8) -> str:
    """Keep the sampled ink colour if legible on the backdrop, else fall back
    to white/black (blending toward the fallback keeps some of the brand hue)."""
    light, dark = "#ffffff", "#141414"
    fallback = light if luminance(mid_bg) < 0.45 else dark
    if not is_hex(color):
        return fallback
    worst = min(contrast_ratio(color, bg) for bg in bg_colors if is_hex(bg))
    if worst >= min_ratio:
        return color
    if worst >= 1.7:
        for t in (0.35, 0.55, 0.75):
            mixed = _mix(color, fallback, t)
            if min(contrast_ratio(mixed, bg) for bg in bg_colors if is_hex(bg)) >= min_ratio:
                return mixed
    return fallback


def _sizes(family: str, W: int, H: int, mini: bool) -> dict[str, int]:
    if family == "strip":
        if mini:
            return {"headline": 30, "subhead": 13, "price": 29, "cta": 13, "disc": 8}
        return {
            "headline": max(30, int(H * 0.205)),
            "subhead": max(13, int(H * 0.092)),
            "price": max(26, int(H * 0.235)),
            "cta": max(13, int(H * 0.088)),
            "disc": max(9, int(H * 0.042)),
        }
    if family == "banner":
        return {
            "headline": max(26, int(H * 0.140)),
            "subhead": max(13, int(H * 0.060)),
            "price": max(30, int(H * 0.165)),
            "cta": max(12, int(H * 0.058)),
            "disc": max(9, int(H * 0.032)),
        }
    if family == "square":
        return {
            "headline": max(18, int(H * 0.138)),
            "subhead": max(10, int(H * 0.060)),
            "price": max(18, int(H * 0.155)),
            "cta": max(10, int(H * 0.056)),
            "disc": max(8, int(H * 0.034)),
        }
    return {  # tall
        "headline": max(22, int(W * 0.135)),
        "subhead": max(12, int(W * 0.060)),
        "price": max(22, int(W * 0.150)),
        "cta": max(12, int(W * 0.055)),
        "disc": max(8, int(W * 0.024)),
    }


def _brand_height(family: str, W: int, H: int, mini: bool) -> int:
    if family == "strip":
        return int(H * 0.58) if mini else int(H * 0.34)
    if family == "banner":
        return int(H * 0.155)
    if family == "square":
        return int(H * 0.135)
    return int(min(H * 0.10, W * 0.20))


def _fit_box(aspect: float, max_w: int, max_h: int) -> tuple[int, int]:
    a = max(float(aspect or 1.0), 0.05)
    w = float(max_w)
    h = w / a
    if h > max_h:
        h = float(max_h)
        w = h * a
    return max(1, int(round(w))), max(1, int(round(h)))


def _panel_sizes(panels: list[Element], direction: str, max_w: int, max_h: int, gap: int) -> list[dict]:
    asp = [max(float(p.aspect or 1.0), 0.1) for p in panels]
    out: list[dict] = []
    if direction == "row":
        k = min(float(max_h), (max_w - gap * max(0, len(panels) - 1)) / sum(asp))
        k = max(k, 1.0)
        for a, p in zip(asp, panels):
            out.append({"src": (p.asset or ""), "aspect": round(a, 4), "w": max(1, int(round(k * a))), "h": max(1, int(round(k)))})
    else:
        k_each = (max_h - gap * max(0, len(panels) - 1)) / len(panels)
        for a, p in zip(asp, panels):
            k = max(1.0, min(k_each, max_w / a))
            out.append({"src": (p.asset or ""), "aspect": round(a, 4), "w": max(1, int(round(k * a))), "h": max(1, int(round(k)))})
    return out


def plan_rich(spec: Spec, key: str, assets_dir: str | Path, compact: bool = False) -> dict[str, Any]:
    """Block layout for posters with real cards/photos: hero photo, card
    bitmaps, badge, headline, CTA, logo lockup and disclaimer are composed
    per target ratio instead of squeezing everything through one visual slot."""
    W, H = SIZES[key]
    family = family_of(W, H)
    mini = family == "strip" and H <= 140
    fs = _sizes(family, W, H, mini)
    assets_dir = Path(assets_dir)

    def asset_uri(e: Element) -> str:
        return (assets_dir / (e.asset or "")).resolve().as_uri()

    bg = spec.background
    if bg.kind == "gradient":
        bg_css = f"linear-gradient({bg.angle}deg, {bg.grad_from}, {bg.grad_to})"
        bg_colors = [bg.grad_from, bg.grad_to]
        mid_bg = bg.color or _mix(bg.grad_from, bg.grad_to, 0.5)
    else:
        bg_css = bg.color or "#ffffff"
        bg_colors = [bg_css]
        mid_bg = bg_css

    elements = [e for e in spec.elements if e.text.strip() or e.asset]
    if compact:
        elements = [e for e in elements if e.priority < 3]

    def of(*types: str) -> list[Element]:
        return [e for e in elements if e.type in types]

    # ---- hero photo / panels -------------------------------------------------
    photos = sorted(of("photo"), key=lambda e: -_area(e))
    hero = photos[0] if photos else None
    panels = sorted(of("panel"), key=lambda e: (round(_center(e)[1] * 4), _center(e)[0]))

    gap = max(3, int(min(W, H) * 0.020))
    hero_plan: Optional[dict] = None
    panel_plan: list[dict] = []
    panel_dir = "row"
    hero_h = 0
    if family == "tall":
        hero_h = int(H * (0.30 if W < 430 else 0.29)) if hero else 0
        panel_dir = "row" if len(panels) >= 2 and W >= 430 else "column"
        panel_plan = _panel_sizes(panels, panel_dir, int(W * 0.90), int(H * (0.26 if W < 430 else 0.22)), gap)
    elif family == "banner":
        panel_dir = "row"
        panel_plan = _panel_sizes(panels, panel_dir, int(W * 0.62), int(H * (0.44 if H >= 380 else 0.38)), gap)
    elif family == "square":
        panel_dir = "row"
        if hero:
            hw, hh = _fit_box(hero.aspect or 1.0, int(W * 0.36), int(H * 0.34))
            hero_plan = {"src": asset_uri(hero), "aspect": hero.aspect, "w": hw, "h": hh}
        panel_plan = _panel_sizes(panels, panel_dir, int(W * 0.92), int(H * 0.28), gap)
    else:  # strip
        panel_dir = "row"
        if hero:
            hw, hh = _fit_box(hero.aspect or 1.0, int(W * (0.14 if mini else 0.19)), int(H * (0.96 if mini else 0.90)))
            hero_plan = {"src": asset_uri(hero), "aspect": hero.aspect, "w": hw, "h": hh}
        panel_plan = _panel_sizes(panels, panel_dir, int(W * (0.35 if len(panels) >= 2 else 0.36)), int(H * (0.92 if mini else 0.86)), gap)
    for item in panel_plan:
        item["src"] = (assets_dir / item["src"]).resolve().as_uri()
    if hero and family in ("tall", "banner"):
        hero_plan = {"src": asset_uri(hero), "aspect": hero.aspect}

    # ---- logo lockup ---------------------------------------------------------
    logos = [e for e in of("logo") if e.asset]
    brand: Optional[dict] = None
    if logos:
        if family == "strip":
            bh = int(H * (0.40 if mini else 0.32))
        elif family == "banner":
            bh = int(H * 0.14)
        elif family == "square":
            bh = int(H * 0.105)
        else:
            bh = int(min(H * 0.085, W * 0.18))
        brand = {"kind": "image", "images": [asset_uri(e) for e in logos[:2]], "height": bh}
    else:
        brand_text = sorted(of("brand"), key=lambda e: _center(e)[1])[:1]
        if brand_text:
            e = brand_text[0]
            brand = {
                "kind": "text",
                "text": e.text.replace("\n", " "),
                "color": _readable(e.style.get("color"), bg_colors, mid_bg, 2.6),
                "height": _brand_height(family, W, H, mini),
                "fs": max(13, int(_brand_height(family, W, H, mini) * 0.55)),
            }

    # ---- headline -------------------------------------------------------------
    headline_els = sorted(of("headline"), key=lambda e: (e.bbox[1], e.bbox[0]))
    if not headline_els:
        subs = sorted(of("subhead", "body"), key=lambda e: -_area(e))
        headline_els = subs[:1]
    headline_text = "\n".join(e.text.strip() for e in headline_els if e.text.strip())
    if compact and headline_text:
        headline_text = "\n".join(headline_text.split("\n")[:2])
    head_color = _readable(headline_els[0].style.get("color") if headline_els else None, bg_colors, mid_bg, 3.0)
    headline = (
        {"text": headline_text, "color": head_color, "fs": fs["headline"], "min": max(12, int(fs["headline"] * 0.42))}
        if headline_text
        else None
    )
    head_ids = {id(e) for e in headline_els}

    # ---- badge / subhead ------------------------------------------------------
    other = [e for e in elements if e.type in ("subhead", "date") and id(e) not in head_ids and e.text.strip()]
    other.sort(key=lambda e: (e.bbox[1], e.bbox[0]))
    badge = None
    sub_els: list[Element] = []
    for e in other:
        flat = e.text.replace("\n", " ").strip()
        pill = e.style.get("pill")
        if badge is None and is_hex(pill) and len(flat) <= 6:
            col = e.style.get("color")
            if not is_hex(col) or contrast_ratio(col, pill) < 3.0:
                col = text_on(pill)
            badge = {"text": flat, "bg": pill, "color": col, "fs": fs["subhead"], "min": max(9, int(fs["subhead"] * 0.62))}
        else:
            sub_els.append(e)

    line_cap = {"strip": 1, "banner": 2, "square": 2, "tall": 2}[family]
    if mini:
        line_cap = 1
    if compact:
        line_cap = min(line_cap, 1)
    sub_lines = [e.text.strip() for e in sub_els][:line_cap]
    sub_text = "\n".join(sub_lines)
    if mini:
        sub_text = sub_text[:20]
    subhead = None
    if sub_text:
        src = next((e.style.get("color") for e in sub_els if e.style.get("color")), None)
        color = _readable(src, bg_colors, mid_bg, 2.6) if src else _readable(_mix(head_color, mid_bg, 0.12), bg_colors, mid_bg, 2.6)
        subhead = {"text": sub_text, "color": color, "fs": fs["subhead"], "min": max(9, int(fs["subhead"] * 0.6))}

    # ---- price ----------------------------------------------------------------
    price_els = sorted(of("price"), key=lambda e: -_area(e))
    price_text = next((e.text.strip() for e in price_els[:1] if e.text.strip()), "")
    price = None
    if price_text:
        price = {
            "text": price_text,
            "color": _readable(price_els[0].style.get("color"), bg_colors, mid_bg, 3.0),
            "fs": fs["price"],
            "min": max(12, int(fs["price"] * 0.5)),
        }

    # ---- accent + CTA ---------------------------------------------------------
    cta_els = sorted(of("cta"), key=lambda e: -_area(e))
    pill_hex = badge["bg"] if badge else None
    accent_pool = [pill_hex] if pill_hex else []
    accent_pool += [p for p in spec.palette if is_hex(p)]
    if headline_els and is_hex(headline_els[0].style.get("color")):
        accent_pool.append(headline_els[0].style["color"])

    def contrast_ok(c: str) -> bool:
        return min(contrast_ratio(c, b) for b in bg_colors) >= 1.65

    accent = next((c for c in accent_pool if contrast_ok(c)), None)
    if not accent:
        accent = "#141414" if luminance(mid_bg) > 0.5 else "#ffffff"

    cta = None
    if cta_els:
        e = cta_els[0]
        cta_pill = e.style.get("pill") if is_hex(e.style.get("pill")) else None
        bgc = cta_pill if cta_pill and contrast_ok(cta_pill) else accent
        color = e.style.get("color") if is_hex(e.style.get("color")) else None
        if not color or contrast_ratio(color, bgc) < 3.0:
            color = "#ffffff" if luminance(bgc) < 0.5 else "#141414"
        cta = {
            "text": e.text.replace("\n", " "),
            "bg": bgc,
            "color": color,
            "fs": fs["cta"],
            "min": max(9, int(fs["cta"] * 0.62)),
        }

    # ---- disclaimer (keep both OCR lines when available) ----------------------
    disc_els = sorted(of("disclaimer"), key=lambda e: (e.bbox[1], e.bbox[0]))
    disc = None
    if disc_els and not compact:
        txt = "\n".join(e.text.replace("\n", " ").strip() for e in disc_els[:2] if e.text.strip())
        if txt:
            e = disc_els[0]
            color = _readable(e.style.get("color"), bg_colors, mid_bg, 2.0) if e.style.get("color") else _mix(head_color, mid_bg, 0.45)
            disc = {"text": txt, "color": color, "fs": fs["disc"]}

    # ---- tall vertical budget --------------------------------------------------
    # Tall slots are narrow but vary a lot in height; estimate the stacked text
    # heights and scale hero + cards down when the column would overflow.
    if family == "tall":
        inner_w = W * 0.93
        vgap = 0.010 * H
        avail = H - 0.018 * H

        def est_lines(text: str, size: int) -> int:
            n = 0
            for seg in (text or "").split("\n"):
                units = sum(1.0 if ord(ch) > 0x2E80 else 0.56 for ch in seg)
                n += max(1, math.ceil(units * size / max(1.0, inner_w * 0.94)))
            return n

        fixed = 0.0
        kids = 0
        if hero:
            kids += 1
        copy_h = 0.0
        copy_parts = 0
        if badge:
            copy_h += badge["fs"] * 1.45
            copy_parts += 1
        if headline:
            copy_h += est_lines(headline["text"], headline["fs"]) * headline["fs"] * 1.10
            copy_parts += 1
        if subhead:
            copy_h += est_lines(subhead["text"], subhead["fs"]) * subhead["fs"] * 1.27
            copy_parts += 1
        if copy_parts:
            copy_h += (copy_parts - 1) * vgap
            fixed += copy_h
            kids += 1
        if price or cta:
            act = 0.004 * H
            if price:
                act += est_lines(price["text"], price["fs"]) * price["fs"] * 1.18
            if cta:
                act = max(act, cta["fs"] * 2.10)
            fixed += act
            kids += 1
        if brand:
            fixed += brand["height"] if brand["kind"] == "image" else brand["fs"] * 1.05
            kids += 1
        if panels:
            kids += 1

        def disc_est() -> float:
            return est_lines(disc["text"], disc["fs"]) * disc["fs"] * 1.34 if disc else 0.0

        if disc:
            fixed += disc_est()
            kids += 1
        media = hero_h + (
            sum(p["h"] for p in panel_plan) if panel_dir == "column" else max((p["h"] for p in panel_plan), default=0)
        )
        budget = (avail - fixed - max(0, kids - 1) * vgap) * 0.97
        if media > budget:
            if disc and media - budget > 0.10 * H:
                fixed -= disc_est()
                disc = None
                kids -= 1
                budget = (avail - fixed - max(0, kids - 1) * vgap) * 0.97
            k = max(0.45, budget / max(1.0, media))
            hero_h = int(hero_h * k)
            for p in panel_plan:
                p["w"] = max(1, int(round(p["w"] * k)))
                p["h"] = max(1, int(round(p["h"] * k)))

    return {
        "key": key, "W": W, "H": H, "family": family, "mini": mini,
        "bg_css": bg_css,
        "layout_file": f"layouts/rich_{family}.html",
        "hero": hero_plan,
        "hero_h": hero_h,
        "hero_aspect": (hero.aspect if hero else None),
        "panels": panel_plan,
        "panel_dir": panel_dir,
        "gap": gap,
        "brand": brand,
        "badge": badge,
        "headline": headline,
        "subhead": subhead,
        "price": price,
        "cta": cta,
        "disc": disc,
        "has_visual": hero is not None,
    }


def plan_photo(spec: Spec, key: str, assets_dir: str | Path, compact: bool = False) -> dict[str, Any]:
    """Photo-band layout: keeps the real photo region (cropped by CSS, never
    regenerated) plus the info strip's copy and logo bitmap, rearranged per
    target ratio. When the target crop shows the baked overlay copy fully the
    overlay is not re-typeset; otherwise the photo is cropped above the baked
    copy and the overlay is typeset on top."""
    W, H = SIZES[key]
    family = family_of(W, H)
    mini = family == "strip" and H <= 140
    fs = _sizes(family, W, H, mini)
    assets_dir = Path(assets_dir)

    def asset_uri(e: Element) -> str:
        return (assets_dir / (e.asset or "")).resolve().as_uri()

    bg_hex = spec.background.color if is_hex(spec.background.color) else "#ffffff"
    elements = [e for e in spec.elements if e.text.strip() or e.asset]
    if compact:
        elements = [e for e in elements if e.priority < 3]

    def of(*types: str) -> list[Element]:
        return [e for e in elements if e.type in types]

    band = of("band")[0]
    r = max(0.2, float(band.aspect or 1.0))
    overlays = sorted(of("overlay"), key=lambda e: (e.bbox[1], e.bbox[0]))
    if overlays:
        t = (min(e.bbox[1] for e in overlays) - band.bbox[1]) / max(1e-6, band.bbox[3] - band.bbox[1])
        t = min(1.0, max(0.2, t))
    else:
        t = 1.0

    # ---- photo slot: baked copy visible vs clean top crop ---------------------
    def classify(a: float) -> str:
        if not overlays or a <= r * 1.002:
            return "baked"
        if a >= r / t + 0.02:
            return "overlay"
        return "snap"

    # Per-size family names the target slot; the visible crop window is chosen
    # from photo aspect and overlay position (see _crop_pos below).
    strip_cols = family == "strip" and bool(overlays)

    def _photo_pos(vis: float) -> float:
        """Vertical object-position (%) that shows the top ~10-13% of the
        photo (headroom) and stops above any slogan baked into the photo."""
        if vis >= 0.999:
            return 0.0
        head = 0.11 if strip_cols else 0.13
        y0 = min(head, max(0.0, (t - 0.015 - vis) if overlays else 0.10))
        return round(100.0 * y0 / (1.0 - vis), 1)

    if family == "tall":
        slot_w = W
        slot_h = min(int(H * 0.74), int(round(W / r)))
    elif family == "banner":
        # Show >= 62% of the photo height; a single portrait stretched to a
        # wide slot would degrade into a head-only strip.
        slot_w = min(int(W * 0.62), int(round(H * r / 0.62)))
        slot_h = H
    elif family == "square":
        slot_w = int(W * 0.62)
        slot_h = H
    elif strip_cols:
        f_keep = 0.50 if mini else 0.58
        slot_w = min(int(round(H * r / f_keep)), int(W * 0.36))
        slot_h = H
    else:
        slot_h = H
        slot_w = int(W * (0.25 if mini else 0.23))

    baked = False
    overlay_plan = None
    photo_pos = 0.0
    if strip_cols:
        # Slogan moves to a typographic column next to the photo; a narrower
        # photo slot keeps head and torso instead of just the head.
        vis = min(1.0, r / max(1e-6, slot_w / max(1, slot_h)))
        photo_pos = _photo_pos(vis)
    else:
        mode = classify(slot_w / max(1, slot_h))
        if mode == "snap":
            if family == "tall":
                h2 = int(round(W / r))
                if h2 <= int(0.76 * H):
                    slot_h = h2
                    mode = "baked"
                else:
                    h2 = int(W / (r / t + 0.02))
                    h2 = max(int(0.42 * H), min(h2, int(0.74 * H)))
                    slot_h = h2
                    mode = "overlay" if classify(slot_w / max(1, slot_h)) != "snap" else "baked"
            else:
                w2 = int(round(slot_h * r))
                max_w = 0.42 * W if family == "strip" else 0.72 * W
                if 0.34 * W <= w2 <= max_w:
                    slot_w = w2
                    mode = "baked"
                else:
                    w2 = int(round(slot_h * (r / t + 0.02)))
                    if w2 <= max_w:
                        slot_w = w2
                        mode = "overlay"
        baked = mode == "baked"
        vis = min(1.0, r / max(1e-6, slot_w / max(1, slot_h)))
        photo_pos = _photo_pos(vis)
    if overlays and not baked and not strip_cols:
        lines: list[str] = []
        for e in overlays:
            lines += [ln.strip() for ln in e.text.split("\n") if ln.strip()]
        if compact:
            lines = lines[:1]
        text = "\n".join(lines)
        color = overlays[0].style.get("color") if is_hex(overlays[0].style.get("color")) else "#ffffff"
        if family == "tall":
            ofs = max(14, int(W * 0.098))
        elif family == "banner":
            ofs = max(12, int(H * 0.088))
        elif family == "square":
            ofs = max(12, int(H * 0.100))
        elif mini:
            ofs = max(8, int(H * 0.135))
        else:
            ofs = max(10, int(H * 0.075))
        overlay_plan = {"text": text, "color": color, "fs": ofs, "min": max(7, int(ofs * 0.55))}

    # ---- info strip -----------------------------------------------------------
    graphics = of("logo", "icon")
    logos = [{"src": asset_uri(e), "aspect": e.aspect or 1.0} for e in graphics if e.asset][:1]
    if family == "tall":
        logo_h = max(20, int(min(H * 0.085, W * 0.26)))
    elif family == "banner":
        logo_h = max(18, int(H * 0.145))
    elif family == "square":
        logo_h = max(14, int(H * 0.145))
    else:
        if strip_cols:
            logo_h = max(14, int(H * (0.50 if mini else 0.26)))
        else:
            logo_h = max(14, int(H * (0.42 if mini else 0.30)))
    logo_plan = {"images": logos, "height": logo_h} if logos else None

    info = [e for e in elements if e.type not in ("band", "overlay", "logo", "icon")]
    bg_colors = [bg_hex]

    def of_i(*types: str) -> list[Element]:
        return sorted([e for e in info if e.type in types], key=lambda e: (e.bbox[1], e.bbox[0]))

    def pick_color(e: Optional[Element], ratio: float = 3.0) -> str:
        return _readable(e.style.get("color") if e else None, bg_colors, bg_hex, ratio)

    heads = of_i("headline")
    if heads:
        top = sorted(heads, key=lambda e: -_area(e))[:1 if compact else 2]
        title_els = sorted(top, key=lambda e: (e.bbox[1], e.bbox[0]))
    else:
        title_els = sorted(of_i("subhead", "body"), key=lambda e: -_area(e))[:1]
    title_text = "\n".join(e.text.replace("\n", " ").strip() for e in title_els if e.text.strip())
    if strip_cols:
        tfs = max(11, int(H * (0.170 if mini else 0.120)))
    elif family == "tall":
        tfs = max(15, int(W * 0.070))
    elif family == "banner":
        tfs = max(14, int(H * 0.070))
    elif family == "square":
        tfs = max(12, int(H * 0.068))
    elif mini:
        tfs = max(10, int(H * 0.155))
    else:
        tfs = max(12, int(H * 0.082))
    title = {"text": title_text, "fs": tfs, "min": max(9, int(tfs * 0.55)), "color": pick_color(title_els[0] if title_els else None)} if title_text else None

    # Secondary copy (product line / campaign tagline). Kept separate from the
    # title so the headline's line breaks stay identical across target sizes.
    # Blocks already used as the title are skipped (no duplicate copy).
    head_ids = {id(e) for e in title_els}
    sub_els = [e for e in of_i("subhead") if id(e) not in head_ids]
    if not sub_els:
        sub_els = [e for e in of_i("body") if id(e) not in head_ids]
    raw_subs = [e.text.replace("\n", " ").strip() for e in sub_els if e.text.strip()]
    # Break before a Latin phrase that follows CJK copy, so OCR reading one
    # line ("永恆新經典 UNIQLO 搖粒絨") and two lines produce the same layout.
    split_subs: list[str] = []
    for chunk in raw_subs:
        split_subs += [part.strip() for part in re.split(r"(?<=[\u4e00-\u9fff])\s+(?=[A-Za-z])", chunk) if part.strip()]
    if family == "strip" and mini:
        sub_lines = [" ".join(raw_subs)[:20]] if raw_subs else []
    else:
        sub_cap = 1 if (family == "strip" or compact) else 2
        sub_lines = split_subs[:sub_cap]
    sub_text = "\n".join(sub_lines)
    if strip_cols:
        sbfs = max(10, int(H * (0.125 if mini else 0.088)))
    elif family == "tall":
        sbfs = max(11, int(W * 0.060))
    elif family == "banner":
        sbfs = max(11, int(H * 0.060))
    elif family == "square":
        sbfs = max(10, int(H * 0.056))
    elif mini:
        sbfs = max(9, int(H * 0.115))
    else:
        sbfs = max(10, int(H * 0.085))
    subhead = (
        {"text": sub_text, "fs": sbfs, "min": max(8, int(sbfs * 0.60)), "color": pick_color(sub_els[0], 2.8)}
        if sub_text
        else None
    )

    price_els = of_i("price")
    price_text = price_els[0].text.replace("\n", " ").strip() if price_els else ""
    if strip_cols:
        pfs = max(13, int(H * (0.225 if mini else 0.155)))
    elif family == "tall":
        pfs = max(20, int(W * 0.115))
    elif family == "banner":
        pfs = max(20, int(H * 0.118))
    elif family == "square":
        pfs = max(16, int(H * 0.125))
    elif mini:
        pfs = max(12, int(H * 0.20))
    else:
        pfs = max(14, int(H * 0.135))
    price = {"text": price_text, "fs": pfs, "min": max(10, int(pfs * 0.55)), "color": pick_color(price_els[0] if price_els else None)} if price_text else None

    cta_els = of_i("cta")
    cta_text = cta_els[0].text.replace("\n", " ").strip() if cta_els else ""
    if strip_cols:
        cfs = max(10, int(H * (0.155 if mini else 0.095)))
    elif family == "tall":
        cfs = max(12, int(W * 0.058))
    elif family == "banner":
        cfs = max(12, int(H * 0.058))
    elif family == "square":
        cfs = max(11, int(H * 0.058))
    elif mini:
        cfs = max(9, int(H * 0.125))
    else:
        cfs = max(11, int(H * 0.070))
    cta = {"text": cta_text, "fs": cfs, "min": max(8, int(cfs * 0.6)), "color": pick_color(cta_els[0] if cta_els else None)} if cta_text else None

    disc_els = of_i("disclaimer", "date")
    disc = None
    if disc_els and not compact:
        dtxt = "\n".join(e.text.replace("\n", " ").strip() for e in disc_els[:2] if e.text.strip())
        if dtxt:
            disc = {"text": dtxt, "fs": max(8, fs["disc"]), "color": pick_color(disc_els[0], 2.0)}

    brand_txt = None
    if not logo_plan:
        bt = of_i("brand")
        if bt:
            btext = bt[0].text.replace("\n", " ").strip()
            bfs = max(10, min(int(logo_h * 0.70), int(W * 0.34 / max(1, len(btext)))))
            brand_txt = {"text": btext, "fs": bfs, "color": pick_color(bt[0])}

    slogan = None
    divider = None
    if strip_cols:
        lines: list[str] = []
        for e in overlays:
            lines += [ln.strip() for ln in e.text.split("\n") if ln.strip()]
        if compact:
            lines = lines[:1]
        stext = "\n".join(lines)
        if stext:
            sfs = max(11, int(H * 0.205)) if mini else max(16, int(H * 0.135))
            slogan = {"text": stext, "fs": sfs, "min": max(8, int(sfs * 0.62)), "color": _readable("#111111", bg_colors, bg_hex, 4.5)}
        # Divider picks up the strongest brand colour from the lockup bitmap.
        accent = None
        logo_el = next((e for e in graphics if e.asset), None)
        if logo_el and is_hex(logo_el.style.get("accent")):
            accent = logo_el.style["accent"]
        if not is_hex(accent):
            best = 0.0
            for hx in spec.palette or []:
                if not is_hex(hx):
                    continue
                rgb = from_hex(hx)
                mx, mn = max(rgb), min(rgb)
                sat = (mx - mn) / max(mx, 1e-6)
                if mx >= 0.25 and sat > best:
                    best, accent = sat, hx
            if best < 0.40:
                accent = "#222222"
        divider = {
            "w": max(2, int(round(H * 0.026))) if mini else max(3, int(round(H * 0.012))),
            "h": int(H * (0.64 if mini else 0.56)),
            "color": accent,
        }

    # Tall targets: reserve vertical room for the info block under the photo.
    # If the photo no longer fits at full width, shrink it proportionally and
    # centre it (never squeeze the text or crop the bottom off the people).
    if family == "tall":
        def est_lines(text: str, size: int) -> int:
            n = 0
            for seg in (text or "").split("\n"):
                units = sum(1.0 if ord(ch) > 0x2E80 else 0.58 for ch in seg)
                n += max(1, math.ceil(units * size / max(1.0, W * 0.86)))
            return n

        need = 0.048 * H
        parts = 0
        if title:
            need += est_lines(title["text"], title["fs"]) * title["fs"] * 1.30
            parts += 1
        if subhead:
            need += est_lines(subhead["text"], subhead["fs"]) * subhead["fs"] * 1.30
            parts += 1
        if price:
            need += price["fs"] * 1.12
            parts += 1
        row_h = 0.0
        if cta:
            row_h = max(row_h, cta["fs"] * 2.25)
        if logo_plan:
            row_h = max(row_h, logo_plan["height"])
        elif brand_txt:
            row_h = max(row_h, brand_txt["fs"] * 1.2)
        if row_h:
            need += row_h + 0.012 * H
            parts += 1
        if disc:
            need += est_lines(disc["text"], disc["fs"]) * disc["fs"] * 1.32
            parts += 1
        need += max(0, parts - 1) * 0.006 * H
        fit_h = max(int(0.42 * H), int(round(H - need)))
        if slot_h > fit_h:
            # Scale the whole photo block down, keeping its aspect ratio, so the
            # visible crop window (baked vs overlay mode) stays unchanged.
            k = fit_h / float(slot_h)
            slot_w = max(1, int(round(slot_w * k)))
            slot_h = fit_h
            vis = min(1.0, r / max(1e-6, slot_w / max(1, slot_h)))
            photo_pos = 0.0 if vis >= 0.999 else _photo_pos(vis)

    layout_file = "layouts/photo_side.html" if family in ("banner", "square") else f"layouts/photo_{family}.html"
    if strip_cols:
        layout_file = "layouts/photo_strip_cols.html"
    return {
        "key": key, "W": W, "H": H, "family": family, "mini": mini,
        "bg_css": bg_hex,
        "layout_file": layout_file,
        "slot_w": slot_w, "slot_h": slot_h, "baked": baked,
        "photo_pos": photo_pos,
        "hero": {"src": asset_uri(band), "aspect": r},
        "overlay": overlay_plan,
        "slogan": slogan,
        "divider": divider,
        "logo": logo_plan,
        "brand_txt": brand_txt,
        "title": title,
        "subhead": subhead,
        "price": price,
        "cta": cta,
        "disc": disc,
        "has_visual": True,
    }


# ------------------------------------------------------------ artwork layouts
# A parsed poster whose whole canvas is one photo / collage is kept as a
# text-free painting ("artwork backdrop"). Three ways to present it:
#   * pinned  : target matches source ratio -> copy pinned at parsed bboxes
#   * plate   : target is portrait-ish -> whole painting centred at full
#               height on a matching backdrop, copy pinned inside the painting
#   * compose : any other ratio -> the whole painting (never cropped, so
#               portraits / clothing stay intact) sits on one side at full
#               height and the copy is re-typeset as a stack beside it
_ART_ROW_WEIGHT = {
    "headline": 1.55,
    "price": 1.15,
    "cta": 0.86,
    "brand": 0.50,
    "subhead": 0.72,
    "body": 0.62,
    "date": 0.55,
    "disclaimer": 0.42,
}
# Salience priors used to pick which rows fit the composed copy column when
# the parsed poster has more copy than the column can hold at a readable size.
_ART_ROW_SALIENCE = {
    "headline": 1.6,
    "price": 1.35,
    "cta": 1.0,
    "brand": 0.75,
    "subhead": 1.0,
    "body": 0.9,
    "date": 0.8,
    "disclaimer": 0.35,
}
# Opacity of the base-colour veil laid over the cover-cropped painting behind
# the re-composed wide copy column (lower = more scene, less text contrast).
_SPLIT_BG_VEIL = 0.86


def _pinned_blocks(spec: Spec, elements: list[Element], scale: float, mid_bg: str) -> list[dict]:
    blocks: list[dict] = []
    src_w = max(1, spec.width)
    src_h = max(1, spec.height)
    for e in sorted([x for x in elements if x.text.strip()], key=lambda x: (x.bbox[1], x.bbox[0])):
        x0, y0, x1, y1 = e.bbox
        by0, by1 = max(0.0, y0 - 0.02), min(1.0, y1 + 0.02)
        hpx = float(e.style.get("hpx") or (y1 - y0) * src_h)
        text = e.text.strip()
        flat = text.replace("\n", "").replace(" ", "")
        # Estimate em-width of the line: CJK glyphs are ~1em, Latin/digits
        # ~0.58em. OCR boxes hug the original lettering, so line width caps
        # the font size too (keeps e.g. a long price on one line).
        em = sum(1.0 if ord(ch) > 0x2E80 else 0.58 for ch in flat) + 0.32 * (len(text) - len(flat))
        fs_h = hpx * scale
        fs_w = ((x1 - x0) * src_w * scale) / em if em > 0 else fs_h
        fs = max(7, int(round(min(fs_h, fs_w * 1.05))))
        heavy = e.type in ("headline", "price", "cta", "brand")
        weight = 800 if heavy else (600 if e.type == "subhead" else 500)
        if heavy and e.style.get("bold") and e.type in ("headline", "price"):
            weight = 900
        pill = e.style.get("pill") if is_hex(e.style.get("pill")) else None
        col = e.style.get("color") if is_hex(e.style.get("color")) else text_on(mid_bg)
        wd = max(x1 - x0 + 0.07, (em * fs * 1.05) / (src_w * scale))
        wd = min(1.0, wd)
        cx = (x0 + x1) / 2.0
        left = min(max(0.0, cx - wd / 2.0), 1.0 - wd)
        blocks.append(
            {
                "slot": e.type,
                "text": text.replace("\n", " ").strip() if pill else text,
                "left": round(left * 100, 2), "top": round(by0 * 100, 2),
                "w": round(wd * 100, 2), "h": round((by1 - by0) * 100, 2),
                "fs": fs, "min": max(6, int(fs * 0.55)),
                "weight": weight, "color": col, "pill": pill,
            }
        )
    return blocks


def _pinned_artwork_plan(spec: Spec, key: str, W: int, H: int, family: str, mini: bool, bg_css: str, bg, elements: list[Element]) -> dict:
    scale = H / max(1, spec.height)
    return {
        "key": key, "W": W, "H": H, "family": family, "mini": mini,
        "bg_css": bg_css, "layout_file": "layouts/backdrop_pos.html",
        "blocks": _pinned_blocks(spec, elements, scale, bg.color or "#ffffff"),
        "has_visual": True,
    }


def _plate_artwork_plan(spec: Spec, key: str, W: int, H: int, family: str, mini: bool, bg, elements: list[Element], art_src: str) -> dict:
    src_ratio = spec.width / max(1, spec.height)
    art_h = H
    art_w = max(1, int(round(H * src_ratio)))
    if art_w > W:
        art_w = W
        art_h = max(1, int(round(W / src_ratio)))
    art_x = (W - art_w) // 2
    art_y = (H - art_h) // 2
    scale = art_h / max(1, spec.height)
    base = bg.color or "#ffffff"
    bg_css = f"linear-gradient(180deg, {_mix(base, '#000000', 0.16)}, {base})"
    return {
        "key": key, "W": W, "H": H, "family": family, "mini": mini,
        "bg_css": bg_css, "layout_file": "layouts/backdrop_plate.html",
        "art_src": art_src, "art_x": art_x, "art_y": art_y, "art_w": art_w, "art_h": art_h,
        "blocks": _pinned_blocks(spec, elements, scale, base),
        "has_visual": True,
    }


def _art_accent(spec: Spec, bg_hex: str) -> str:
    best, best_score = None, -1.0
    for c in spec.palette:
        if not is_hex(c):
            continue
        rgb = from_hex(c) or (0.0, 0.0, 0.0)
        sat = max(rgb) - min(rgb)
        score = min(contrast_ratio(c, bg_hex), 5.0) * 0.6 + sat * 4.0
        if score > best_score:
            best, best_score = c, score
    return best or ("#141414" if luminance(bg_hex) > 0.5 else "#ffffff")


def _art_salience(e: Element) -> float:
    """Row pick score: role prior x source glyph height (px)."""
    h = float(e.style.get("hpx") or 14.0)
    return _ART_ROW_SALIENCE.get(e.type, 0.8) * max(4.0, h)


def _art_rows_legacy(spec: Spec, elements: list[Element], copy_w: int, copy_h: int, compact: bool, bg_hex: str, bg_colors: list[str], mid_bg: str) -> list[dict]:
    """Original row picker, kept for very short copy columns (copy_h < 140).

    Only the most essential rows (largest headline, first price, CTA) are kept
    so every glyph stays above the OCR-readable size on 728x90-type strips.
    """
    els = [e for e in elements if e.text.strip() and (len(e.text.strip()) > 1 or e.type in ("price", "cta"))]
    brand = sorted([e for e in els if e.type == "brand"], key=lambda e: (e.bbox[1], e.bbox[0]))[:1]
    heads = sorted([e for e in els if e.type == "headline"], key=lambda e: -_area(e))[: (1 if compact else 2)]
    heads = sorted(heads, key=lambda e: e.bbox[1])
    prices = sorted([e for e in els if e.type == "price"], key=lambda e: -_area(e))
    ctas = sorted([e for e in els if e.type == "cta"], key=lambda e: -_area(e))[:1]
    sec = sorted([e for e in els if e.type in ("subhead", "body", "date", "disclaimer")], key=lambda e: (e.bbox[1], e.bbox[0]))
    if len(prices) > 1 and not compact and copy_h >= 210:
        sec = sorted(sec + [prices[1]], key=lambda e: (e.bbox[1], e.bbox[0]))
    max_sec = 0 if compact else (3 if copy_h >= 240 else (2 if copy_h >= 150 else 1))
    sec = sec[:max_sec]
    if not heads:
        pool = sorted([e for e in els if e.type in ("subhead", "body", "price")], key=lambda e: -_area(e))
        if pool:
            heads = [pool[0]]
            sec = [e for e in sec if e is not pool[0]]
    items = brand + heads + sec + prices[:1] + ctas
    seen: set[int] = set()
    items = [e for e in items if not (id(e) in seen or seen.add(id(e)))]
    if copy_w < 170:
        items = [e for e in items if e.type != "brand"]
    if copy_h < 140:
        ordered: list[Element] = []
        if heads:
            ordered.append(max(heads, key=_area))
        if prices:
            ordered.append(prices[0])
        if ctas:
            ordered.append(ctas[0])
        if len(ordered) < 3 and not compact:
            # A strip with no headline / price / CTA would carry a single line:
            # fill up to three rows with the most salient remaining copy.
            have = {id(e) for e in ordered}
            pool = sorted([e for e in els if id(e) not in have], key=lambda e: (-_art_salience(e), e.bbox[1]))
            ordered += pool[: 3 - len(ordered)]
            ordered.sort(key=lambda e: (e.bbox[1], e.bbox[0]))
        seen2: set[int] = set()
        items = [e for e in ordered if not (id(e) in seen2 or seen2.add(id(e)))] or items[:2]
    # Drop secondary lines that merely repeat part of a longer selected line
    # (e.g. a stray brand wordmark next to the full brand + tagline line).
    def _norm(t: str) -> str:
        return t.replace("\n", "").replace(" ", "").lower()

    if len(items) > 1:
        kept_items: list[Element] = []
        for i, e in enumerate(items):
            ne = _norm(e.text)
            dup = any(
                j != i and ne and _norm(o.text) != ne and ne in _norm(o.text) and e.priority >= o.priority
                for j, o in enumerate(items)
            )
            if not dup:
                kept_items.append(e)
        items = kept_items or items
    if not items:
        return []
    weights = []
    for e in items:
        base = _ART_ROW_WEIGHT.get(e.type, 0.70)
        hpx = float(e.style.get("hpx") or 14.0)
        weights.append(base * max(0.80, min(1.50, (hpx / 22.0) ** 0.35)))
    tot = sum(weights)
    min_h = max(8.0, copy_h * 0.085)
    hs = [max(min_h, copy_h * w / tot) for w in weights]
    s = sum(hs)
    hs = [h * copy_h / s for h in hs]
    pill_hex = next((e.style.get("pill") for e in ctas if is_hex(e.style.get("pill"))), None)
    accent = pill_hex or _art_accent(spec, bg_hex)
    rows: list[dict] = []
    for e, h in zip(items, hs):
        is_pill = e.type == "cta"
        color = _readable(e.style.get("color"), bg_colors, mid_bg, 3.0 if e.type in ("headline", "price", "cta") else 2.5)
        pill = None
        if is_pill:
            pill = accent if is_hex(accent) else text_on(mid_bg)
            tc = e.style.get("color") if is_hex(e.style.get("color")) else None
            if not tc or contrast_ratio(tc, pill) < 2.2:
                tc = text_on(pill)
            color = tc
        text = e.text.replace("\n", " ").strip() if is_pill else e.text.strip()
        flat = text.replace("\n", "").replace(" ", "")
        em = sum(1.0 if ord(ch) > 0x2E80 else 0.58 for ch in flat) + 0.32 * (len(text) - len(flat))
        # Single-line rows: size from row height AND the column width so the
        # text starts at a size that already fits the column.
        avail_w = copy_w * (0.58 if is_pill else 0.96)
        fs_fit = avail_w / max(em, 1.0)
        fs = max(6, int(round(min(h * 0.64, fs_fit))))
        weight = 800 if e.type in ("headline", "price", "cta") else (600 if e.type in ("subhead", "brand") else 500)
        if e.type in ("headline", "price") and e.style.get("bold"):
            weight = 900
        rows.append(
            {
                "slot": e.type,
                "text": text,
                "h": int(round(h)),
                "w": 58 if is_pill else 100,
                "fs": fs, "min": max(5, int(fs * 0.45)),
                "weight": weight, "color": color, "pill": pill,
            }
        )
    return rows


def _art_rows(spec: Spec, elements: list[Element], copy_w: int, copy_h: int, compact: bool, bg_hex: str, bg_colors: list[str], mid_bg: str) -> list[dict]:
    """Copy stack for the composed layout, ranked by salience.

    The column budget is derived from copy_h (~26px per row). Secondary rows
    are picked by source glyph size x role weight instead of their y position,
    so a dense poster keeps its big price/bonus lines rather than the tiny
    header lines at the top. Both prices are kept when there is room. Very
    short columns fall back to the legacy head+price+CTA picker.
    """
    if copy_h < 140:
        return _art_rows_legacy(spec, elements, copy_w, copy_h, compact, bg_hex, bg_colors, mid_bg)

    def hpx(e: Element) -> float:
        return float(e.style.get("hpx") or 14.0)

    els = [e for e in elements if e.text.strip() and (len(e.text.strip()) > 1 or e.type in ("price", "cta"))]
    brand = sorted([e for e in els if e.type == "brand"], key=lambda e: (e.bbox[1], e.bbox[0]))[:1]
    heads = sorted([e for e in els if e.type == "headline"], key=lambda e: -_area(e))[: (1 if compact else 2)]
    heads = sorted(heads, key=lambda e: e.bbox[1])
    n_price = 1 if (compact or copy_h < 150) else 2
    prices = sorted([e for e in els if e.type == "price"], key=lambda e: -_area(e))[:n_price]
    ctas = sorted([e for e in els if e.type == "cta"], key=lambda e: -_area(e))[:1]
    fixed = brand + heads + prices + ctas

    rest = [
        e for e in els
        if e.type in ("subhead", "body", "date", "disclaimer")
        and all(e is not o for o in fixed)
    ]
    base_n = len(brand) + len(heads) + len(ctas) + (1 if prices else 0)
    if compact:
        max_sec = 1 if copy_h >= 150 else 0
    else:
        # one row per ~26px of copy height, with a floor for the fixed slots
        budget = int((copy_h - 14 * base_n) / 26.0)
        max_sec = max(0, budget - (len(prices) - 1))
    rest.sort(key=lambda e: (-_art_salience(e), e.bbox[1]))
    sec = sorted(rest[:max_sec], key=lambda e: (e.bbox[1], e.bbox[0]))

    if not heads:
        pool = sorted([e for e in els if e.type in ("subhead", "body", "price")], key=lambda e: -_area(e))
        if pool:
            heads = [pool[0]]
            sec = [e for e in sec if e is not pool[0]]

    items = brand + heads + sec + prices + ctas
    seen: set[int] = set()
    items = [e for e in items if not (id(e) in seen or seen.add(id(e)))]
    if copy_w < 170:
        items = [e for e in items if e.type != "brand"]
    if not items:
        return []

    # Drop secondary lines that merely repeat part of a longer selected line
    # (e.g. a stray brand wordmark next to the full brand + tagline line).
    def _norm(t: str) -> str:
        return t.replace("\n", "").replace(" ", "").lower()

    if len(items) > 1:
        kept_items: list[Element] = []
        for i, e in enumerate(items):
            ne = _norm(e.text)
            dup = any(
                j != i and ne and _norm(o.text) != ne and ne in _norm(o.text) and e.priority >= o.priority
                for j, o in enumerate(items)
            )
            if not dup:
                kept_items.append(e)
        items = kept_items or items

    weights = []
    for e in items:
        base = _ART_ROW_WEIGHT.get(e.type, 0.70)
        weights.append(base * max(0.80, min(1.50, (hpx(e) / 22.0) ** 0.35)))
    tot = sum(weights)
    # rows share the column; the floor shrinks when many rows must fit
    min_h = min(max(8.0, copy_h * 0.085), copy_h / max(1, len(items)))
    hs = [max(min_h, copy_h * w / tot) for w in weights]
    s = sum(hs)
    hs = [h * copy_h / s for h in hs]
    pill_hex = next((e.style.get("pill") for e in ctas if is_hex(e.style.get("pill"))), None)
    accent = pill_hex or _art_accent(spec, bg_hex)
    rows: list[dict] = []
    for e, h in zip(items, hs):
        is_pill = e.type == "cta"
        color = _readable(e.style.get("color"), bg_colors, mid_bg, 3.0 if e.type in ("headline", "price", "cta") else 2.5)
        pill = None
        if is_pill:
            pill = accent if is_hex(accent) else text_on(mid_bg)
            tc = e.style.get("color") if is_hex(e.style.get("color")) else None
            if not tc or contrast_ratio(tc, pill) < 2.2:
                tc = text_on(pill)
            color = tc
        text = e.text.replace("\n", " ").strip() if is_pill else e.text.strip()
        flat = text.replace("\n", "").replace(" ", "")
        em = sum(1.0 if ord(ch) > 0x2E80 else 0.58 for ch in flat) + 0.32 * (len(text) - len(flat))
        # Single-line rows: size from row height AND the column width so the
        # text starts at a size that already fits the column.
        avail_w = copy_w * (0.58 if is_pill else 0.96)
        fs_fit = avail_w / max(em, 1.0)
        fs = max(6, int(round(min(h * 0.64, fs_fit))))
        weight = 800 if e.type in ("headline", "price", "cta") else (600 if e.type in ("subhead", "brand") else 500)
        if e.type in ("headline", "price") and e.style.get("bold"):
            weight = 900
        rows.append(
            {
                "slot": e.type,
                "text": text,
                "h": int(round(h)),
                "w": 58 if is_pill else 100,
                "fs": fs, "min": max(5, int(fs * 0.45)),
                "weight": weight, "color": color, "pill": pill,
            }
        )
    return rows


def _compose_artwork_plan(spec: Spec, key: str, W: int, H: int, family: str, mini: bool, bg, bg_colors: list[str], mid_bg: str, elements: list[Element], art_src: str, compact: bool = False) -> dict:
    src_ratio = spec.width / max(1, spec.height)
    tgt_ratio = W / max(1, H)
    if src_ratio < 0.9 and 0.55 <= tgt_ratio < 0.9:
        # portrait target from a portrait source: framed plate, painting shown
        # whole at full height, copy pinned inside it
        return _plate_artwork_plan(spec, key, W, H, family, mini, bg, elements, art_src)
    if tgt_ratio > src_ratio:
        orient = "row"
        art_h = H
        art_w = max(1, int(round(H * src_ratio)))
        if art_w > int(W * 0.55):
            art_w = int(W * 0.55)
            art_h = max(1, int(round(art_w / src_ratio)))
        pad_x, pad_y = round(W * 0.030), round(H * 0.070)
        copy_w = max(40, W - art_w - 2 * pad_x)
        copy_h = max(24, H - 2 * pad_y)
    else:
        orient = "col"
        art_w = W
        art_h = max(1, int(round(W / src_ratio)))
        if art_h > int(H * 0.55):
            art_h = int(H * 0.55)
            art_w = max(1, int(round(art_h * src_ratio)))
        pad_x, pad_y = round(W * 0.055), round(H * 0.040)
        copy_w = max(40, W - 2 * pad_x)
        copy_h = max(24, H - art_h - 2 * pad_y)
    rows = _art_rows(spec, elements, copy_w, copy_h, compact, bg.color or "#ffffff", bg_colors, mid_bg)
    base = bg.color or "#ffffff"
    if luminance(base) > 0.45:
        slight = _mix(base, "#ffffff", 0.25)
    else:
        slight = _mix(base, "#000000", 0.18)
    bg_css = f"linear-gradient(160deg, {slight}, {base})"
    tex = getattr(bg, "texture", 0.0)
    # Strips (mini) only get the painted backdrop when the artwork is clearly
    # photographic; flat graphic posters keep the plain gradient at that size.
    if orient == "row" and ((not mini and tex >= 0.34) or (mini and tex >= 0.40)):
        # Wide canvas: let the preserved painting tint the whole field
        # (cover-cropped and veiled by the poster base colour) instead of a
        # flat gradient, so palette / scene cues survive the re-composition.
        # Flat graphic backdrops (low texture) stay on the plain gradient so
        # they are not dirtied by an enlarged, repeated copy of themselves.
        rgb = from_hex(base) or (1.0, 1.0, 1.0)
        veil = f"rgba({int(round(rgb[0] * 255))},{int(round(rgb[1] * 255))},{int(round(rgb[2] * 255))},{_SPLIT_BG_VEIL})"
        bg_css = f"linear-gradient({veil}, {veil}), url('{art_src}') center/cover no-repeat, {base}"
    return {
        "key": key, "W": W, "H": H, "family": family, "mini": mini,
        "bg_css": bg_css, "layout_file": "layouts/backdrop_split.html",
        "orient": orient, "art_src": art_src, "art_w": art_w, "art_h": art_h,
        "pad_x": pad_x, "pad_y": pad_y, "blocks": rows,
        "has_visual": True,
    }


def plan_layout(spec: Spec, key: str, assets_dir: str | Path, compact: bool = False) -> dict[str, Any]:
    """Build the template context for one target size."""
    if any(e.type == "band" for e in spec.elements):
        return plan_photo(spec, key, assets_dir, compact)
    if any(e.type == "panel" for e in spec.elements):
        return plan_rich(spec, key, assets_dir, compact)
    W, H = SIZES[key]
    family = family_of(W, H)
    mini = family == "strip" and H <= 140
    fs = _sizes(family, W, H, mini)
    assets_dir = Path(assets_dir)

    def asset_uri(name: str) -> str:
        return (assets_dir / name).resolve().as_uri()

    bg = spec.background
    if bg.kind == "gradient":
        bg_css = f"linear-gradient({bg.angle}deg, {bg.grad_from}, {bg.grad_to})"
        bg_colors = [bg.grad_from, bg.grad_to]
        mid_bg = bg.color or _mix(bg.grad_from, bg.grad_to, 0.5)
    else:
        bg_css = bg.color or "#ffffff"
        bg_colors = [bg_css]
        mid_bg = bg_css
    artwork = getattr(bg, "asset", None)
    if artwork:
        # Full-bleed artwork backdrop: the preserved, text-free painting.
        bg_css = f"url('{asset_uri(artwork)}') center/cover no-repeat {bg.color or '#ffffff'}"

    def readable(color, ratio: float = 2.6) -> str:
        if artwork:
            return color if is_hex(color) else text_on(mid_bg)
        return _readable(color, bg_colors, mid_bg, ratio)

    raw_elements = [e for e in spec.elements if e.text.strip() or e.asset]
    if compact:
        raw_elements = [e for e in raw_elements if e.priority < 3]

    if artwork:
        src_ratio = spec.width / max(1, spec.height)
        tgt_ratio = W / max(1, H)
        if abs(tgt_ratio / src_ratio - 1.0) <= 0.08:
            # Same proportion as the source: reproduce the original
            # composition by pinning every copy block at its parsed bbox over
            # the text-free painting.
            return _pinned_artwork_plan(spec, key, W, H, family, mini, bg_css, bg, raw_elements)
        return _compose_artwork_plan(spec, key, W, H, family, mini, bg, bg_colors, mid_bg, raw_elements, asset_uri(artwork), compact)

    elements = raw_elements

    def of(*types: str) -> list[Element]:
        return [e for e in elements if e.type in types]

    # ---- brand: logo image, or a short text wordmark -------------------------
    brand_images = [e for e in of("logo") if e.asset]
    images = sorted([e for e in elements if e.asset], key=lambda e: -_area(e))
    if not brand_images:
        for img in images:  # small emblem on the left edge
            cx, _ = _center(img)
            if _area(img) < 0.06 and cx < 0.38 and (img.aspect or 1) < 2.4:
                brand_images = [img]
                break
    brand_images = brand_images[:2]
    brand_ids = {id(e) for e in brand_images}
    brand_text = sorted(of("brand"), key=lambda e: _center(e)[1])[:1]
    brand: Optional[dict] = None
    if brand_images:
        brand = {
            "kind": "image",
            "images": [asset_uri(e.asset) for e in brand_images if e.asset],
            "height": _brand_height(family, W, H, mini),
        }
    elif brand_text:
        e = brand_text[0]
        bh = _brand_height(family, W, H, mini)
        brand = {
            "kind": "text",
            "text": e.text.replace("\n", " "),
            "color": readable(e.style.get("color"), 2.6),
            "height": bh,
            "fs": max(13, int(bh * 0.58)),
        }

    # ---- hero visual: largest non-brand image ---------------------------------
    hero: Optional[Element] = None
    min_area = 0.01 if compact else 0.025
    for img in images:
        if id(img) not in brand_ids and _area(img) >= min_area:
            hero = img
            break
    visual = {"src": asset_uri(hero.asset), "aspect": hero.aspect or 1.0} if hero else None

    # ---- headline -------------------------------------------------------------
    headline_els = sorted(of("headline"), key=lambda e: (e.bbox[1], e.bbox[0]))
    if not headline_els:  # promote the biggest subhead/body so text is never empty
        subs = sorted(of("subhead", "body"), key=lambda e: -_area(e))
        headline_els = subs[:1]
    headline_text = "\n".join(e.text.strip() for e in headline_els if e.text.strip())
    if compact and headline_text:
        headline_text = "\n".join(headline_text.split("\n")[:2])
    head_color = readable(headline_els[0].style.get("color") if headline_els else None, 3.0)
    headline = (
        {"text": headline_text, "color": head_color, "fs": fs["headline"], "min": max(12, int(fs["headline"] * 0.42))}
        if headline_text
        else None
    )

    # ---- subheads: subhead / date / body, dates before plain copy -------------
    head_ids = {id(e) for e in headline_els}
    sub_els = [e for e in elements if e.type in ("subhead", "date", "body") and id(e) not in head_ids]
    sub_els.sort(key=lambda e: (0 if e.type in ("subhead", "date") else 1, e.bbox[1], e.bbox[0]))
    if compact:
        sub_els = [e for e in sub_els if e.priority < 3][:2]
    sub_lines = [e.text.strip() for e in sub_els if e.text.strip()]
    if headline_text:  # drop subhead lines that repeat the headline
        hflat = headline_text.replace("\n", "").replace(" ", "")
        sub_lines = [ln for ln in sub_lines if ln.replace(" ", "") not in hflat]
    line_cap = {"strip": 1, "banner": 2, "square": 3, "tall": 3}[family]
    if compact:
        line_cap = min(line_cap, 2 if family in ("square", "tall") else 1)
    if mini:
        line_cap = 1
    sub_lines = sub_lines[:line_cap]
    sub_text = "\n".join(sub_lines)
    if mini:
        sub_text = sub_text[:24]
    subhead = None
    if sub_text:
        src = next((e.style.get("color") for e in sub_els if e.style.get("color")), None)
        color = readable(src, 2.6) if src else readable(_mix(head_color, mid_bg, 0.12), 2.6)
        subhead = {"text": sub_text, "color": color, "fs": fs["subhead"], "min": max(9, int(fs["subhead"] * 0.6))}

    # ---- price ----------------------------------------------------------------
    price_els = sorted(of("price"), key=lambda e: -_area(e))
    price_text = next((e.text.strip() for e in price_els[:1] if e.text.strip()), "")
    price = None
    if price_text:
        color = readable(price_els[0].style.get("color"), 3.0)
        price = {"text": price_text, "color": color, "fs": fs["price"], "min": max(12, int(fs["price"] * 0.5))}

    # ---- accent + CTA ---------------------------------------------------------
    cta_els = sorted(of("cta"), key=lambda e: -_area(e))
    accent_pool = [e.style["pill"] for e in cta_els if is_hex(e.style.get("pill"))]
    pill_hex = accent_pool[0] if accent_pool else None
    accent_pool += [p for p in spec.palette if is_hex(p)]
    if headline_els and is_hex(headline_els[0].style.get("color")):
        accent_pool.append(headline_els[0].style["color"])

    def contrast_ok(c: str) -> bool:
        return min(contrast_ratio(c, b) for b in bg_colors) >= 1.65

    accent = next((c for c in ([pill_hex] if pill_hex else []) + accent_pool if contrast_ok(c)), None)
    if not accent:
        accent = "#141414" if luminance(mid_bg) > 0.5 else "#ffffff"

    cta = None
    if cta_els:
        e = cta_els[0]
        bgc = pill_hex if pill_hex and contrast_ok(pill_hex) else accent
        color = e.style.get("color") if is_hex(e.style.get("color")) else None
        if not color or contrast_ratio(color, bgc) < 3.0:
            color = "#ffffff" if luminance(bgc) < 0.5 else "#141414"
        cta = {"text": e.text.replace("\n", " "), "bg": bgc, "color": color, "fs": fs["cta"], "min": max(9, int(fs["cta"] * 0.62))}

    # ---- disclaimer ------------------------------------------------------------
    disc_els = sorted(of("disclaimer"), key=lambda e: -_area(e))
    disc = None
    if disc_els and not mini:
        e = disc_els[0]
        color = readable(e.style.get("color"), 2.0) if e.style.get("color") else _mix(head_color, mid_bg, 0.45)
        disc = {"text": e.text.replace("\n", " "), "color": color, "fs": fs["disc"]}

    return {
        "key": key, "W": W, "H": H, "family": family, "mini": mini,
        "bg_css": bg_css,
        "brand": brand, "headline": headline, "subhead": subhead,
        "price": price, "cta": cta, "visual": visual, "disc": disc,
        "has_visual": visual is not None,
    }
