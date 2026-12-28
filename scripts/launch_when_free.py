"""Retry a Kaggle launch every 2 minutes until Kaggle accepts it (2 GPU sessions max).

    python scripts/launch_when_free.py --name kahaan-answer-fused ...            (args for kaggle_answer_launch.py)
    python scripts/launch_when_free.py --script scripts/kaggle_pipeline_test.py --after kahaan-answer-fused --skip-data
Log: results/logs/launch_when_free.log
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "results" / "logs" / "launch_when_free.log"


def log(msg: str) -> None:
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(time.strftime("[%H:%M:%S] ") + msg + "\n")


def main() -> None:
    args = sys.argv[1:]
    script = str(ROOT / "scripts" / "kaggle_answer_launch.py")
    after = None
    if "--script" in args:
        i = args.index("--script")
        script = str(ROOT / args[i + 1])
        del args[i:i + 2]
    if "--after" in args:
        i = args.index("--after")
        after = args[i + 1]
        del args[i:i + 2]
    sys.path.insert(0, str(ROOT / "scripts"))
    from kaggle_launch import kaggle, username

    user = username()
    name = Path(script).stem
    while after:
        s = kaggle("kernels", "status", f"{user}/{after}", check=False).upper()
        if any(x in s for x in ("RUNNING", "QUEUED", "COMPLETE")):
            log(f"{name}: {after} has started; now trying to launch")
            break
        time.sleep(120)
    for attempt in range(150):
        r = subprocess.run([sys.executable, script, *args], capture_output=True, text=True, encoding="utf-8",
                           errors="replace")
        out = (r.stdout + r.stderr).strip().splitlines()
        log(f"{name} attempt {attempt + 1}: {out[-1] if out else ''}")
        if "successfully pushed" in (r.stdout + r.stderr).lower():
            return
        time.sleep(120)


if __name__ == "__main__":
    main()
