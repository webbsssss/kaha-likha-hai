"""Chain the Kaggle runs without anyone watching: start each answer job when its inputs and a GPU slot are free,
and download every finished run into results/kaggle/<name>/.

    python scripts/auto_pipeline.py          (run in the background; log in results/logs/auto_pipeline.log)

Plan:
  kahaan-read-markdown done -> start kahaan-answer-txt  (Patram on OCR / PDF text, and the MMLongBench-Doc jobs)
  kahaan-read-cards done    -> start kahaan-answer-img  (Patram on page images; reads any missing cards first)
Kaggle allows 2 GPU sessions at a time, so a refused start is retried every 2 minutes.
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from kaggle_launch import kaggle, username  # noqa: E402

PY = sys.executable
LOG = ROOT / "results" / "logs" / "auto_pipeline.log"
JOBS = [
    {"after": "kahaan-read-markdown", "name": "kahaan-answer-txt",
     "args": ["--cards-kernel", "", "--job-regex", r"\|mmlb\||\|P2\||\|P3\|", "--hours", "3", "--max-minutes", "150"]},
    {"after": "kahaan-read-cards", "name": "kahaan-answer-img",
     "args": ["--cards-kernel", "kahaan-read-cards", "--pipelines", "P1", "--conditions", "clean,photo",
              "--fill-cards", "clean,photo", "--hours", "4", "--max-minutes", "215"]},
]
WATCH = ["kahaan-read-cards", "kahaan-read-markdown", "kahaan-answer-txt", "kahaan-answer-img"]


def log(msg: str) -> None:
    line = time.strftime("[%H:%M:%S] ") + msg
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def status(user: str, name: str) -> str:
    out = kaggle("kernels", "status", f"{user}/{name}", check=False)
    for s in ("COMPLETE", "RUNNING", "QUEUED", "ERROR", "CANCEL"):
        if s in out.upper():
            return s
    return "NONE"


def fetch(name: str) -> None:
    r = subprocess.run([PY, str(ROOT / "scripts" / "kaggle_fetch.py"), name, "--tail", "5"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    log(f"fetched {name}: " + " | ".join(r.stdout.strip().splitlines()[-3:]))


def launch(job: dict) -> bool:
    r = subprocess.run([PY, str(ROOT / "scripts" / "kaggle_answer_launch.py"), "--name", job["name"], "--skip-data",
                        *job["args"]], capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = (r.stdout + r.stderr).strip()
    ok = "successfully pushed" in out.lower()
    log(f"launch {job['name']}: {'OK' if ok else 'not started'} :: {out.splitlines()[-1] if out else ''}")
    return ok


def main() -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    user = username()
    started, fetched = set(), set()
    log("watcher started")
    while True:
        states = {n: status(user, n) for n in WATCH}
        for n, s in states.items():
            if s in ("COMPLETE", "ERROR") and n not in fetched and (n in started or n.startswith("kahaan-read")):
                fetch(n)
                fetched.add(n)
        for job in JOBS:
            if job["name"] in started:
                continue
            if states.get(job["after"]) in ("COMPLETE", "ERROR") and launch(job):
                started.add(job["name"])
        log("states: " + ", ".join(f"{n.replace('kahaan-', '')}={s}" for n, s in states.items()))
        if all(j["name"] in fetched for j in JOBS):
            log("all runs finished and fetched")
            return
        time.sleep(120)


if __name__ == "__main__":
    main()
