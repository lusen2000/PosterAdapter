"""Deterministic renderer: plan -> HTML/CSS -> headless Chromium PNG."""
from __future__ import annotations

import os
from pathlib import Path

from jinja2 import Environment, FileSystemLoader
from markupsafe import Markup

PACKAGE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = PACKAGE_DIR / "templates"
STATIC_DIR = PACKAGE_DIR / "static"
BROWSER_CHANNEL = os.environ.get("EXPERT_BROWSER_CHANNEL") or os.environ.get("POSTER_BROWSER_CHANNEL", "msedge")


class Renderer:
    def __init__(self) -> None:
        self._pw = None
        self._browser = None
        self.env = Environment(loader=FileSystemLoader(str(TEMPLATES_DIR)), autoescape=True)
        base_css = (TEMPLATES_DIR / "layouts" / "base.css").read_text(encoding="utf-8")
        fit_js = (STATIC_DIR / "fit.js").read_text(encoding="utf-8")
        font_url = (STATIC_DIR / "NotoSansSC-VF.ttf").as_uri()
        self.font_css = (
            "@font-face{font-family:'PosterSans';src:url('%s') format('truetype');"
            "font-weight:100 900;font-display:block;}" % font_url
        )
        self.page_template = self.env.get_template("page.html")
        self.base_css, self.fit_js = Markup(base_css), Markup(fit_js)

    async def start(self) -> None:
        if self._browser is not None:
            return
        from playwright.async_api import async_playwright

        self._pw = await async_playwright().start()
        last_err: Exception | None = None
        for kwargs in ([{"channel": BROWSER_CHANNEL}] if BROWSER_CHANNEL else []) + [{}]:
            try:
                self._browser = await self._pw.chromium.launch(
                    headless=True, args=["--hide-scrollbars", "--force-color-profile=srgb"], **kwargs
                )
                return
            except Exception as exc:
                last_err = exc
        raise RuntimeError(f"cannot launch Chromium/Edge: {last_err}")

    async def close(self) -> None:
        if self._browser is not None:
            await self._browser.close()
            self._browser = None
        if self._pw is not None:
            await self._pw.stop()
            self._pw = None

    def build_html(self, plan: dict) -> str:
        return self.page_template.render(
            font_css=Markup(self.font_css),
            base_css=self.base_css,
            fit_js=self.fit_js,
            layout=plan.get("layout_file") or f"layouts/{plan['family']}.html",
            **plan,
        )

    async def render(self, plan: dict, html_path: Path, png_path: Path) -> list[str]:
        """Render a plan to PNG; returns layout issues reported by fit.js."""
        html_path.write_text(self.build_html(plan), encoding="utf-8")
        png_path.parent.mkdir(parents=True, exist_ok=True)
        W, H = int(plan["W"]), int(plan["H"])
        context = await self._browser.new_context(viewport={"width": W, "height": H}, device_scale_factor=1)
        try:
            page = await context.new_page()
            await page.goto(html_path.resolve().as_uri(), wait_until="load", timeout=20000)
            await page.wait_for_function("window.__ready === true", timeout=15000)
            issues = await page.evaluate("window.__issues")
            await page.locator("#canvas").screenshot(path=str(png_path), type="png")
            return issues or []
        finally:
            await context.close()
