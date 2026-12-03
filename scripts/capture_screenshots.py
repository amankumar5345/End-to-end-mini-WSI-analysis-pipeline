"""Capture README screenshots of the running PathoLens app with Playwright.

Runs a real analysis on the bundled sample slide, then photographs each page.
Nothing is mocked: pages that need the CAMELYON16 model show their real
"model unavailable" state unless weights/ contains it.

Usage (server already running on :8000):
    pip install playwright && python -m playwright install chromium
    python scripts/capture_screenshots.py --base http://127.0.0.1:8000 --out assets/screenshots
"""

from __future__ import annotations

import argparse
import asyncio
import io
from pathlib import Path

PAGES = [
    ("overview", True),
    ("explorer", False),
    ("tissue", True),
    ("patches", True),
    ("qc", True),
    ("stain", True),
    ("heatmap", False),
    ("performance", True),
    ("edge", True),
    ("datasets", False),
]


async def capture(base: str, out: Path, width: int, height: int) -> list[Path]:
    from PIL import Image
    from playwright.async_api import async_playwright

    out.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        page = await browser.new_page(viewport={"width": width, "height": height})
        await page.goto(f"{base}/#/new")
        await page.get_by_role("button", name="Use this slide").first.click()
        await page.get_by_role("button", name="Start analysis").click()
        # The app's CSP forbids eval, so wait on DOM text instead of wait_for_function.
        await page.locator(".topbar").get_by_text("Completed").wait_for(timeout=180_000)

        async def shot(name: str, full: bool) -> None:
            png = await page.screenshot(full_page=full)
            img = Image.open(io.BytesIO(png)).convert("RGB")
            if full and img.height > 2400:
                img = img.crop((0, 0, img.width, 2400))
            path = out / f"{name}.webp"
            img.save(path, "WEBP", quality=82, method=6)
            saved.append(path)

        await page.goto(f"{base}/#/new")
        await page.wait_for_timeout(1500)
        await shot("new-analysis", False)
        for route, full in PAGES:
            await page.goto(f"{base}/#/{route}")
            await page.wait_for_timeout(2000)
            if route == "explorer":
                await page.get_by_text("Tissue mask").first.click()
                await page.get_by_text("Extracted patches").first.click()
                await page.wait_for_timeout(800)
            if route == "patches":
                await page.locator(".patch").nth(3).click()
                await page.wait_for_timeout(800)
            await shot(route, full)
        await browser.close()
    return saved


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--out", type=Path, default=Path("assets/screenshots"))
    ap.add_argument("--width", type=int, default=1440)
    ap.add_argument("--height", type=int, default=900)
    args = ap.parse_args()
    for path in asyncio.run(capture(args.base, args.out, args.width, args.height)):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
