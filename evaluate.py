"""Print every result in the write-up from the committed result files. No GPU, about a minute on a laptop.

    python evaluate.py

What it runs, in order:
  1. scripts/eval_reading.py    how much of each page the readers recover (clean renders and phone photos)
  2. scripts/eval_retrieval.py  BM25 search over each reader's text (RQ1)
  3. scripts/eval_search.py     BM25 vs Param2 vs hybrid; English vs Hindi vs translated Hindi (RQ2)
     scripts/real_search.py     the same search on real phone photos of one printed policy
  4. scripts/score_answers.py   answers, page citations, "not found", silent errors (RQ3 + MMLongBench-Doc)
  5. scripts/trust_check.py     is each answer really on the page it cites? (the app's badge)
  6. scripts/audit_scorer.py    agreement of the automatic scorer with a careful reading of 40 sampled answers
  7. speed and cost of reading pages with Patram on the GPU we used

To re-create the GPU results themselves (Patram reads and answers), see README "Reproduce the GPU steps".
"""
from __future__ import annotations

import json
import runpy
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = ["eval_reading.py", "eval_retrieval.py", "eval_search.py", "real_search.py", "score_answers.py", "trust_check.py",
         "audit_scorer.py"]


def speed() -> None:
    rows = []
    for f in sorted((ROOT / "results").glob("kaggle/*/reads/*/*/*/p*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        rows.append((r["task"], r["condition"], r["seconds"], r["new_tokens"], r["prompt_tokens"],
                     ", ".join(sorted(set(r["env"].get("gpus", [])))) or "?", r["env"].get("dtype")))
    if not rows:
        print("no Patram reads yet")
        return
    print(f"{'task':9} {'cond':6} {'reads':>5} {'s/page':>7} {'pages/min':>9} {'out tok':>8} {'in tok':>7}  GPU")
    out = {}
    for task in ("card", "markdown"):
        for cond in ("clean", "photo"):
            sel = [r for r in rows if r[0] == task and r[1] == cond]
            if not sel:
                continue
            s = statistics.mean(r[2] for r in sel)
            out[f"{task}|{cond}"] = {"reads": len(sel), "seconds_per_page": round(s, 2),
                                     "pages_per_minute": round(60 / s, 2),
                                     "new_tokens": round(statistics.mean(r[3] for r in sel), 1),
                                     "prompt_tokens": round(statistics.mean(r[4] for r in sel), 1),
                                     "gpu": sel[0][5], "dtype": sel[0][6]}
            o = out[f"{task}|{cond}"]
            print(f"{task:9} {cond:6} {len(sel):5} {s:7.1f} {60 / s:9.2f} {o['new_tokens']:8.0f} "
                  f"{o['prompt_tokens']:7.0f}  {o['gpu']} ({o['dtype']})")
    # Cost per 1,000 pages if the same GPU time were rented (Kaggle itself is free).
    for name, usd_per_hour in (("2x T4 at $0.70/h (typical cloud rate for two T4s)", 0.70),):
        c = out.get("card|clean")
        if c:
            print(f"cost per 1,000 pages, card reading, {name}: ${1000 * c['seconds_per_page'] / 3600 * usd_per_hour:.2f}")
    (ROOT / "results" / "speed.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


def main() -> None:
    sys.path.insert(0, str(ROOT))
    for step in STEPS:
        print("\n" + "=" * 100 + f"\n{step}\n" + "=" * 100)
        sys.argv = [step]
        runpy.run_path(str(ROOT / "scripts" / step), run_name="__main__")
    print("\n" + "=" * 100 + "\nspeed and cost\n" + "=" * 100)
    speed()


if __name__ == "__main__":
    main()
