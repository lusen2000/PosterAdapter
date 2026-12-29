"""Seedream (Doubao) generative baseline + offline preparation.

Coexists with the deterministic adapter (`expert_adapt.py`); nothing here is imported
by the parse -> plan -> render pipeline.

Two subcommands:

  generate  Call the Volcengine Ark images/generations API (Seedream) for each
            source poster (default 300x600) and each of the other 7 sizes with
            the fixed prompt:
              把这个图适配成{w}x{h}的条幅广告 要求包含所有内容、基本元素和背景风格不变 排版合理
            Raw outputs go to <out>/posterXX/posterXX_<key>_seedream.png.
            Key comes from ARK_API_KEY (environment or a local .env file) or
            --api-key; use --dry-run to inspect the plan without sending.

  prepare   Offline, no key needed. Converts raw outputs from either the
            Doubao client or the API into evaluation-ready PNGs at the exact
            target pixel size:
              <out>/posterXX/<key>.png
            Client watermark is kept as-is (used for comparison unchanged);
            API calls set watermark=false so API outputs are clean.

Examples:
    export ARK_API_KEY=...
    python seedream_adapt.py generate --posters 09,13,15
    python seedream_adapt.py generate --posters 09 --dry-run
    python seedream_adapt.py prepare --src gen_Seedream --out gen_Seedream_eval
    python eval/score.py --det output_train10 --gen gen_Seedream_eval --skip-size 300x600

"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from expert.sizes import ORDER, SIZES  # noqa: E402

DEFAULT_BASE_URL = "https://ark.cn-beijing.volces.com/api/v3/images/generations"
DEFAULT_MODEL = "doubao-seedream-5-5-261028"
SOURCE_SIZE = "300x600"
TARGET_SIZES = [k for k in ORDER if k != SOURCE_SIZE]
PROMPT_TEMPLATE = (
    "把这个图适配成{w}x{h}的条幅广告 "
    "要求包含所有内容、基本元素和背景风格不变 排版合理"
)


# --------------------------------------------------------------------- helpers
def poster_id(num: str | int) -> str:
    return f"poster{int(num):02d}"


def parse_poster_arg(text: str) -> list[str]:
    out: list[str] = []
    for part in re.split(r"[,\s]+", text.strip()):
        if not part:
            continue
        mt = re.search(r"(\d+)", part)
        if mt:
            out.append(poster_id(mt.group(1)))
    return out


def find_sources(src_dir: Path, posters: list[str] | None, source_size: str) -> list[tuple[str, Path]]:
    if posters:
        out: list[tuple[str, Path]] = []
        for pid in posters:
            path = src_dir / f"{pid}_{source_size}.png"
            if not path.exists():
                cands = sorted(src_dir.glob(f"{pid}_*{source_size}*.png"))
                path = cands[0] if cands else path
            out.append((pid, path))
        return out
    found: list[tuple[str, Path]] = []
    for p in sorted(src_dir.glob(f"poster*_{source_size}.png")):
        mt = re.match(r"poster(\d+)_", p.name)
        if mt:
            found.append((poster_id(mt.group(1)), p))
    return found


def prompt_for(key: str, template: str) -> str:
    kw, kh = SIZES[key]
    return template.replace("{w}", str(kw)).replace("{h}", str(kh))


def target_pixels(key: str, megapixels: float = 2.4, multiple: int = 32,
                  min_pixels: int = 921600, max_pixels: int = 8294400) -> tuple[int, int]:
    """Pixel size at (almost exactly) the target aspect ratio near ~2.4MP.

    Searches multiples of 32 around the nominal area, preferring the closest
    aspect ratio so the later resize to the exact target causes no distortion.
    """
    kw, kh = SIZES[key]
    ar = kw / kh
    area = min(max(megapixels * 1_000_000.0, float(min_pixels)), float(max_pixels))
    h0 = math.sqrt(area / ar)
    best: tuple[float, int, int] | None = None
    m_lo = max(1, int(math.floor(h0 * 0.80 / multiple)))
    m_hi = max(m_lo + 1, int(math.ceil(h0 * 1.25 / multiple)))
    for m in range(m_lo, m_hi + 1):
        gh = m * multiple
        w_est = gh * ar / multiple
        for k in (int(math.floor(w_est)), int(round(w_est)), int(math.ceil(w_est))):
            if k < 1:
                continue
            gw = k * multiple
            total = gw * gh
            if total < min_pixels or total > max_pixels:
                continue
            rel_ar = abs((gw / gh) / ar - 1.0)
            rel_area = abs(math.log(total / area))
            cost = rel_ar * 20.0 + rel_area
            if best is None or cost < best[0]:
                best = (cost, gw, gh)
    if best is None:
        gw = max(multiple, int(round(math.sqrt(area * ar) / multiple)) * multiple)
        gh = max(multiple, int(round(math.sqrt(area / ar) / multiple)) * multiple)
        return gw, gh
    return best[1], best[2]


def data_uri(path: Path) -> str:
    ext = path.suffix.lower().lstrip(".") or "png"
    if ext == "jpg":
        ext = "jpeg"
    mime = f"image/{ext}"
    payload = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{payload}"


def build_payload(model: str, prompt: str, image_uri: str, gen_size: tuple[int, int],
                  watermark: bool = False) -> dict:
    return {
        "model": model,
        "prompt": prompt,
        "image": image_uri,
        "size": f"{gen_size[0]}x{gen_size[1]}",
        "response_format": "b64_json",
        "watermark": bool(watermark),
    }


def _http_post_json(url: str, api_key: str, payload: dict, timeout: int) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def explain_error(msg: str) -> str:
    """Short, actionable hint for the common Ark API errors."""
    if "SetLimitExceeded" in msg:
        return ("account/model usage limit hit: open the Ark console -> 开通管理, either raise "
                "the model usage limit or turn OFF 安心体验模式 (Safe Experience Mode); "
                "note that closing it cannot be undone and billing then uses your balance.")
    if "ModelNotOpen" in msg:
        return ("model not activated for this account: open the Ark console -> 开通管理 and "
                "activate this model, or pass another --model.")
    if "InvalidApiKey" in msg or "AuthenticationError" in msg or "401" in msg:
        return "check ARK_API_KEY in .env / environment / --api-key."
    if "AccountOverdue" in msg or "InsufficientBalance" in msg:
        return "account balance is not enough: top up in the Volcengine billing console."
    return ""


def call_seedream(url: str, api_key: str, payload: dict, timeout: int = 180,
                  retries: int = 3) -> dict:
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        try:
            return _http_post_json(url, api_key, payload, timeout)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")
            last_err = RuntimeError(f"HTTP {exc.code}: {body[:500]}")
            retryable = exc.code == 429 or 500 <= exc.code < 600
            if not retryable or attempt >= retries:
                raise last_err from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            if attempt >= retries:
                raise
        time.sleep(min(20.0, 2.0 * (2 ** attempt)))
    raise RuntimeError(str(last_err))


def extract_image(data: dict, timeout: int = 120) -> tuple[bytes, str]:
    items = data.get("data") or []
    if not items:
        err = data.get("error") or {}
        raise RuntimeError(f"empty response: {err or data}")
    item = items[0]
    if item.get("error"):
        raise RuntimeError(f"generation error: {item['error']}")
    if item.get("b64_json"):
        return base64.b64decode(item["b64_json"]), "b64_json"
    url = item.get("url")
    if not url:
        raise RuntimeError(f"response item has neither b64_json nor url: {item}")
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.read(), "url"


# -------------------------------------------------------------------- generate
def cmd_generate(args: argparse.Namespace) -> int:
    src_dir = Path(args.src_dir)
    out_dir = Path(args.out)
    posters = parse_poster_arg(args.posters) if args.posters else None
    sources = find_sources(src_dir, posters, args.source_size)
    if not sources:
        print(f"No source posters matching poster*_{args.source_size}.png in {src_dir}")
        return 2
    targets = [k for k in parse_sizes(args.sizes)] or [k for k in TARGET_SIZES if k != args.source_size]
    if args.source_size in targets:
        targets = [k for k in targets if k != args.source_size]
    if not targets:
        print("No target sizes selected")
        return 2

    api_key = args.api_key or os.environ.get("ARK_API_KEY") or os.environ.get("VOLC_ARK_API_KEY")
    if not api_key and not args.dry_run:
        print("Missing API key. Set ARK_API_KEY in the environment or pass --api-key.")
        print("Use --dry-run to inspect the request plan without calling the API.")
        return 2

    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "_manifest.jsonl"
    min_pixels = 3_686_400 if ("4-5" in args.model or "4.5" in args.model) else 921_600
    done = skipped = failed = 0

    for pid, src in sources:
        if not src.exists():
            print(f"Missing source: {src}")
            failed += 1
            continue
        with Image.open(src) as im:
            sw, sh = im.size
        if (sw, sh) != SIZES[args.source_size]:
            print(f"Warning: {src.name} is {sw}x{sh}, expected {SIZES[args.source_size]}")
        uri: str | None = None
        for key in targets:
            dst = out_dir / pid / f"{pid}_{key}_seedream.png"
            if dst.exists() and not args.overwrite:
                print(f"skip {pid} {key} (exists)")
                skipped += 1
                continue
            kw, kh = SIZES[key]
            prompt = prompt_for(key, args.prompt_template)
            gen_size = target_pixels(key, args.megapixels, min_pixels=min_pixels)
            if args.dry_run:
                print(
                    f"[dry-run] {pid}: {src.name} -> {key} "
                    f"(request {gen_size[0]}x{gen_size[1]}, final {kw}x{kh}) | {prompt}"
                )
                continue
            try:
                if uri is None:
                    if src.stat().st_size > 30 * 1024 * 1024:
                        print(f"Source too large (>30MB): {src}")
                        failed += 1
                        break
                    uri = data_uri(src)
                payload = build_payload(args.model, prompt, uri, gen_size, watermark=args.watermark)
                t0 = time.time()
                data = call_seedream(args.base_url, api_key, payload, args.timeout, args.retries)
                raw, via = extract_image(data, args.timeout)
                dst.parent.mkdir(parents=True, exist_ok=True)
                with Image.open(io.BytesIO(raw)) as out_im:
                    out_im = out_im.convert("RGB")
                    out_im.save(dst, format="PNG")
                    got = out_im.size
                entry = {
                    "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "poster": pid,
                    "size": key,
                    "source": str(src),
                    "file": str(dst),
                    "model": args.model,
                    "prompt": prompt,
                    "requested_size": f"{gen_size[0]}x{gen_size[1]}",
                    "returned_size": f"{got[0]}x{got[1]}",
                    "final_size": f"{kw}x{kh}",
                    "via": via,
                    "elapsed": round(time.time() - t0, 2),
                    "usage": data.get("usage"),
                }
                with open(manifest_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
                done += 1
                print(f"ok   {pid} {key}: {got[0]}x{got[1]} ({entry['elapsed']}s)")
            except Exception as exc:  # keep the batch running
                failed += 1
                print(f"FAIL {pid} {key}: {exc}")
                hint = explain_error(str(exc))
                if hint:
                    print(f"     -> {hint}")
            time.sleep(max(0.0, args.sleep))

    print(f"generate done: {done} generated, {skipped} skipped, {failed} failed -> {out_dir}")
    return 0 if failed == 0 else 1


def parse_sizes(text: str) -> list[str]:
    if not text:
        return []
    out = []
    for part in re.split(r"[,\s]+", text.strip()):
        if not part:
            continue
        if part in SIZES:
            out.append(part)
        else:
            print(f"Ignoring unknown size: {part}")
    return out


# --------------------------------------------------------------------- prepare
def _key_from_name(name: str) -> str | None:
    for key in SIZES:
        if key in name:
            return key
    return None


def infer_target_key(path: Path) -> str:
    """Prefer exact size token in filename; otherwise use the image aspect ratio."""
    key = _key_from_name(path.stem)
    if key is not None:
        return key
    with Image.open(path) as im:
        ar = im.width / im.height
    return min(SIZES, key=lambda k: abs(math.log(ar / (SIZES[k][0] / SIZES[k][1]))))


def cmd_prepare(args: argparse.Namespace) -> int:
    src = Path(args.src)
    out = Path(args.out)
    if not src.exists():
        print(f"Source folder not found: {src}")
        return 2
    skip_keys = {args.source_size} | set(parse_sizes(args.exclude_sizes))
    if args.include_source:
        skip_keys.discard(args.source_size)
    out.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []
    expected = [k for k in TARGET_SIZES if k not in skip_keys]
    if args.include_source and args.source_size not in expected:
        expected.append(args.source_size)

    for d in sorted(src.iterdir()):
        if not d.is_dir():
            continue
        mt = re.match(r"poster[_\-]?(\d+)", d.name)
        if not mt:
            continue
        pid = poster_id(mt.group(1))
        got: dict[str, Path] = {}
        for png in sorted(d.glob("*.png")):
            if png.name.startswith("_"):
                continue
            key = infer_target_key(png)
            if key in skip_keys:
                continue
            if key in got:
                print(f"warning {pid}: duplicate candidate for {key}: {got[key].name} vs {png.name}; keeping the first")
                continue
            dst = out / pid / f"{key}.png"
            if dst.exists() and not args.overwrite:
                got[key] = png
                continue
            with Image.open(png) as im:
                im = im.convert("RGB")
                raw_size = im.size
                kw, kh = SIZES[key]
                if im.size != (kw, kh):
                    im = im.resize((kw, kh), Image.LANCZOS)
                dst.parent.mkdir(parents=True, exist_ok=True)
                im.save(dst, format="PNG")
            got[key] = png
            manifest.append(
                {
                    "poster": pid,
                    "size": key,
                    "raw": str(png),
                    "file": str(dst),
                    "raw_px": f"{raw_size[0]}x{raw_size[1]}",
                    "final_px": f"{SIZES[key][0]}x{SIZES[key][1]}",
                }
            )
            print(f"prepared {pid} {key}: {png.name} {raw_size[0]}x{raw_size[1]} -> {SIZES[key][0]}x{SIZES[key][1]}")
        missing = [k for k in expected if k not in got]
        if missing:
            print(f"warning {pid}: missing {', '.join(missing)}")

    if manifest:
        (out / "_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"prepare done: {len(manifest)} file(s) -> {out}")
    return 0


# ------------------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Seedream (Doubao) baseline: generate via Ark API and prepare for eval.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="call the Seedream API for 300x600 sources x 7 other sizes")
    g.add_argument("--src-dir", default=str(ROOT / "hk_retail_60_png"))
    g.add_argument("-o", "--out", default=str(ROOT / "gen_Seedream_api"))
    g.add_argument("--posters", default="", help="comma separated ids, e.g. 09,13,15 (default: all posterXX_300x600.png)")
    g.add_argument("--source-size", default=SOURCE_SIZE, choices=ORDER)
    g.add_argument("--sizes", default="", help="comma separated target sizes (default: the other 7 sizes)")
    g.add_argument("--model", default=DEFAULT_MODEL)
    g.add_argument("--base-url", default=DEFAULT_BASE_URL)
    g.add_argument("--api-key", default="", help="defaults to $ARK_API_KEY")
    g.add_argument("--prompt-template", default=PROMPT_TEMPLATE)
    g.add_argument("--megapixels", type=float, default=2.4)
    g.add_argument("--watermark", action="store_true", help="ask the API to add its watermark (default: false)")
    g.add_argument("--sleep", type=float, default=1.0)
    g.add_argument("--timeout", type=int, default=180)
    g.add_argument("--retries", type=int, default=3)
    g.add_argument("--overwrite", action="store_true")
    g.add_argument("--dry-run", action="store_true", help="print the plan and prompts without calling the API")
    g.set_defaults(func=cmd_generate)

    p = sub.add_parser("prepare", help="offline: normalize raw outputs to exact target sizes for eval")
    p.add_argument("--src", default=str(ROOT / "gen_Seedream"))
    p.add_argument("-o", "--out", default=str(ROOT / "gen_Seedream_eval"))
    p.add_argument("--source-size", default=SOURCE_SIZE, choices=ORDER)
    p.add_argument("--include-source", action="store_true", help="also copy the 300x600 source as a target")
    p.add_argument("--exclude-sizes", default="", help="comma separated sizes to skip")
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=cmd_prepare)
    return ap


def _load_dotenv() -> None:
    env = ROOT / ".env"
    if not env.exists():
        return
    for raw in env.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    _load_dotenv()
    args = build_parser().parse_args()
    raise SystemExit(args.func(args))


if __name__ == "__main__":
    main()
