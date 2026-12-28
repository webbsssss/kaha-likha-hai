"""Check a Kaggle run and download its output.

    python scripts/kaggle_fetch.py kaha-patram-smoke --status
    python scripts/kaggle_fetch.py kaha-patram-smoke            # download output to results/kaggle/<name>/
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kaggle_launch import ROOT, kaggle, username  # noqa: E402


def print_log(folder: Path, tail: int) -> None:
    for log in folder.glob("*.log"):
        text = log.read_text(encoding="utf-8", errors="replace")
        try:  # Kaggle stores the log as a JSON list of {"stream_name", "time", "data"}
            lines = "".join(e.get("data", "") for e in json.loads(text)).splitlines()
        except json.JSONDecodeError:
            lines = text.splitlines()
        print("\n".join(lines[-tail:]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--tail", type=int, default=60)
    a = ap.parse_args()
    ref = f"{username()}/{a.name}"
    print(kaggle("kernels", "status", ref, check=False).strip())
    if a.status:
        return
    # Runs started before the project rename live on Kaggle as kahaan-*; keep them under the new local names.
    dst = ROOT / "results" / "kaggle" / a.name.replace("kahaan-", "kaha-")
    dst.mkdir(parents=True, exist_ok=True)
    print(kaggle("kernels", "output", ref, "-p", str(dst), check=False).strip()[-800:])
    reads = list((dst / "reads").rglob("*.json")) if (dst / "reads").exists() else []
    print(f"{len(reads)} read files in {dst.relative_to(ROOT)}")
    print_log(dst, a.tail)


if __name__ == "__main__":
    main()
