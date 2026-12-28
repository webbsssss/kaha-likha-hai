"""Refresh every deliverable from the GPU results: fetch, score, headline numbers, failures, README, write-up,
slides, video, explorer.

    python scripts/finalize.py [--no-fetch] [--no-video]
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
RUNS = ["kaha-answer-img", "kaha-answer-base", "kaha-answer-fused", "kaha-pipeline-test"]


def run(*args: str) -> None:
    print(">>", " ".join(args), flush=True)
    r = subprocess.run([PY, *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    tail = (r.stdout + r.stderr).strip().splitlines()[-4:]
    print("   " + "\n   ".join(tail), flush=True)


def main() -> None:
    if "--no-fetch" not in sys.argv:
        sys.path.insert(0, str(ROOT / "scripts"))
        from kaggle_launch import kaggle, username

        user = username()
        for name in RUNS:
            if "COMPLETE" in kaggle("kernels", "status", f"{user}/{name}", check=False).upper():
                run("scripts/kaggle_fetch.py", name, "--tail", "2")
    run("scripts/eval_reading.py")
    run("scripts/eval_retrieval.py")
    run("scripts/eval_search.py")
    run("scripts/real_search.py")
    run("scripts/score_answers.py")
    run("scripts/trust_check.py")
    run("scripts/audit_scorer.py")
    run("-c", "import runpy, sys; sys.argv=['evaluate.py']; runpy.run_path('evaluate.py')['speed']()")
    for group in ("insurance|F1|photo|en", "insurance|P1|clean|en", "insurance|F2|photo|en"):
        run("scripts/failures.py", group)
    run("scripts/headline.py")
    run("scripts/make_readme_results.py")
    run("scripts/make_writeup.py")
    run("scripts/make_slides.py")
    if "--no-video" not in sys.argv:
        run("scripts/make_video.py")
        if (ROOT / "build" / "anumit_video" / "words.json").exists():
            run("scripts/make_video_voice.py")
    run("scripts/make_explorer.py")


if __name__ == "__main__":
    main()
