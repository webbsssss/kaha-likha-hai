"""Record the demo app answering questions (local, CPU mode, recorded Patram answers): build/video/app_demo.mp4

    python scripts/record_app.py
Starts app.py on port 7861, drives it with Playwright (installed Edge), records a 1920x1080 video, converts to mp4.
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build" / "video"
QUESTIONS = [("मोतियाबिंद (cataract) के ऑपरेशन के लिए कितना कवर मिलता है?", "HDFC ERGO Arogya Sanjeevani"),
             ("What is the yearly premium for a 40-year-old with Rs 5 lakh cover?", "HDFC ERGO Arogya Sanjeevani")]


def main() -> None:
    import imageio_ffmpeg
    from playwright.sync_api import sync_playwright

    env = {"GRADIO_SERVER_PORT": "7861", "PYTHONIOENCODING": "utf-8"}
    import os

    server = subprocess.Popen([sys.executable, str(ROOT / "app.py")], cwd=ROOT, env={**os.environ, **env},
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        import requests

        for _ in range(60):
            try:
                if requests.get("http://127.0.0.1:7861", timeout=2).status_code == 200:
                    break
            except requests.RequestException:
                pass
            time.sleep(1)
        vids = OUT / "rec"
        vids.mkdir(parents=True, exist_ok=True)
        for old in vids.glob("*.webm"):
            old.unlink()
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="msedge", headless=True)

            def wait_done(pg, limit_s: float = 90) -> None:
                """Wait until Gradio has finished the request (no 'processing' timer left on the page)."""
                pg.wait_for_timeout(800)
                t0 = time.time()
                while time.time() - t0 < limit_s and pg.get_by_text("processing", exact=False).count():
                    pg.wait_for_timeout(300)
                pg.wait_for_timeout(1200)

            # Warm-up, not recorded: the first request loads the index and renders pages.
            warm = browser.new_context(viewport={"width": 1920, "height": 1080})
            wp = warm.new_page()
            wp.goto("http://127.0.0.1:7861")
            wp.wait_for_timeout(3000)
            for q, _prod in QUESTIONS:
                wp.get_by_text(q[:18], exact=False).first.click()
                wp.wait_for_timeout(600)
                wp.get_by_role("button", name="Ask").click()
                wait_done(wp)
            warm.close()
            ctx = browser.new_context(viewport={"width": 1920, "height": 1080}, device_scale_factor=1,
                                      record_video_dir=str(vids), record_video_size={"width": 1920, "height": 1080})
            page = ctx.new_page()
            page.goto("http://127.0.0.1:7861")
            page.wait_for_timeout(3000)
            for q, _prod in QUESTIONS:
                # Clicking an example row fills both the question and the policy.
                page.get_by_text(q[:18], exact=False).first.click()
                page.wait_for_timeout(900)
                page.get_by_role("button", name="Ask").click()
                wait_done(page)
                page.wait_for_timeout(2500)
                page.mouse.wheel(0, 450)
                page.wait_for_timeout(3500)
                page.mouse.wheel(0, -450)
                page.wait_for_timeout(900)
            ctx.close()
            browser.close()
        webm = next(vids.glob("*.webm"))
        mp4 = OUT / "app_demo.mp4"
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", str(webm), "-vf", "scale=1920:1080,fps=25",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an", str(mp4)], check=True, capture_output=True)
        print("wrote", mp4.relative_to(ROOT))
    finally:
        server.terminate()


if __name__ == "__main__":
    main()
