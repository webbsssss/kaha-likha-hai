"""Render HTML to PNG (slides, 1920x1080) or PDF (write-up, A4) with the installed Microsoft Edge.

    python scripts/render.py png docs/slides/slide1.html build/video/slide1.png
    python scripts/render.py pdf docs/writeup.html docs/writeup.pdf
"""
from __future__ import annotations

import sys
from pathlib import Path


def render(kind: str, src: str, dst: str) -> None:
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
        page.goto(Path(src).resolve().as_uri())
        page.wait_for_timeout(400)
        if kind == "png":
            page.screenshot(path=dst, full_page=False)
        else:
            page.pdf(path=dst, format="A4", print_background=True,
                     margin={"top": "12mm", "bottom": "12mm", "left": "13mm", "right": "13mm"})
        browser.close()


if __name__ == "__main__":
    render(*sys.argv[1:4])
