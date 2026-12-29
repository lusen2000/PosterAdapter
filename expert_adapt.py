"""Adapt one marketing poster image to all 8 supported ad sizes.

Usage:
    python expert_adapt.py poster.png
    python expert_adapt.py poster.png -o results
    python expert_adapt.py poster.png --keep-assets   # also keep parse() crops in results/_assets/
"""
from __future__ import annotations

import argparse
import asyncio
import shutil
import tempfile
import time
from pathlib import Path

from PIL import Image

from expert.parser import parse
from expert.planner import plan_layout
from expert.renderer import Renderer
from expert.sizes import ORDER, match_size

ROOT = Path(__file__).resolve().parent


async def adapt(image_path: Path, out_dir: Path, keep_assets: bool = False) -> int:
    try:
        with Image.open(image_path) as im:
            w, h = im.size
    except Exception:
        print(f"Cannot read image: {image_path}")
        return 2
    if match_size(w, h) is None:
        print(f"Unsupported ratio {w}x{h}. Supported sizes: {', '.join(ORDER)}")
        return 2

    out_dir.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="expert_adapt_"))
    if keep_assets:
        # Persistent folder next to the PNGs so the crops can be inspected.
        assets = out_dir / "_assets"
        if assets.exists():
            shutil.rmtree(assets)
    else:
        assets = work / "assets"
    t0 = time.time()
    try:
        # 1. parse source poster once
        spec = parse(image_path, assets)
        print(f"Parsed {image_path.name} ({w}x{h}): {len(spec.elements)} elements, {spec.background.kind} background")
        if keep_assets:
            kinds = {e.asset: e.type for e in spec.elements if e.asset}
            if spec.background.asset:
                kinds[spec.background.asset] = "background"
            names = sorted(assets.iterdir(), key=lambda p: (int(p.stem[3:]) if p.stem.startswith("img") and p.stem[3:].isdigit() else 0, p.name)) if assets.exists() else []
            listing = ", ".join(f"{p.name}={kinds.get(p.name, '?')}" for p in names)
            print(f"Kept {len(names)} asset(s) in {assets}: {listing}")

        # 2. render every target size
        renderer = Renderer()
        await renderer.start()
        try:
            for key in ORDER:
                plan = plan_layout(spec, key, assets)
                best = work / f"{key}.png"
                issues = await renderer.render(plan, work / f"{key}.html", best)
                if issues:
                    # Retry with the tighter layout (drops optional copy, caps lines).
                    alt = work / f"{key}_compact.png"
                    alt_plan = plan_layout(spec, key, assets, compact=True)
                    alt_issues = await renderer.render(alt_plan, work / f"{key}.html", alt)
                    if len(alt_issues) <= len(issues):
                        best, issues = alt, alt_issues
                shutil.copyfile(best, out_dir / f"{key}.png")
                if issues:
                    print(f"  warning {key}: {', '.join(issues[:3])}")
        finally:
            await renderer.close()

        print(f"Saved {len(ORDER)} PNGs to {out_dir} ({time.time() - t0:.1f}s)")
        return 0
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Adapt one poster to the 8 supported ad sizes.")
    ap.add_argument("image", help="input poster image (PNG/JPG/WEBP)")
    ap.add_argument("-o", "--out", default=str(ROOT / "output"), help="output folder (default: ./output)")
    ap.add_argument("--keep-assets", action="store_true", help="keep parse() crops in <out>/_assets/ for inspection")
    args = ap.parse_args()

    image = Path(args.image)
    if not image.exists():
        print(f"Input not found: {image}")
        raise SystemExit(2)
    raise SystemExit(asyncio.run(adapt(image, Path(args.out).resolve(), keep_assets=args.keep_assets)))


if __name__ == "__main__":
    main()
