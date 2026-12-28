"""Retry `scripts/kaggle_answer_launch.py ARGS...` every 2 minutes until Kaggle accepts it (2 GPU sessions max).

    python scripts/launch_when_free.py --name kahaan-answer-fused --pipelines P1,P2 --job-regex "\\|F[12]\\|" ...
Log: results/logs/launch_when_free.log
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "results" / "logs" / "launch_when_free.log"


def main() -> None:
    args = sys.argv[1:]
    for attempt in range(120):
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "kaggle_answer_launch.py"), *args],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        out = (r.stdout + r.stderr).strip().splitlines()
        last = out[-1] if out else ""
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(time.strftime("[%H:%M:%S] ") + f"attempt {attempt + 1}: {last}\n")
        if "successfully pushed" in (r.stdout + r.stderr).lower():
            return
        time.sleep(120)


if __name__ == "__main__":
    main()
