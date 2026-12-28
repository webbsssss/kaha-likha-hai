"""Where does the system fail? Categorise every miss of a pipeline and print examples.

    python scripts/failures.py [group]      default group: insurance|F1|photo|en (Patram on photos, fused search)

Categories (answerable questions):  search miss    no gold page among the 3 pages Patram saw
                                    false "not found"  gold page shown, Patram said NOT_FOUND
                                    wrong reading  gold page shown, answer wrong
                                    wrong page     answer right but cited a non-gold page (counted separately)
Unanswerable questions:             answered anyway (a silent error)
Writes results/failures.json.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    group = sys.argv[1] if len(sys.argv) > 1 else "insurance|F1|photo|en"
    scored = json.loads((ROOT / "results" / "answers_scored.json").read_text(encoding="utf-8"))
    qs = {q["qid"]: q for q in map(json.loads, open(ROOT / "data" / "questions" / "questions.jsonl", encoding="utf-8"))}
    _, pipe, cond, lang = group.split("|")
    rows = [d for d in scored["detail"] if d["job"].split("|")[1:] == [pipe, cond, lang] and d["job"][:2] != "MM"]
    cats, examples = Counter(), {}
    for d in rows:
        qid = d["job"].split("|")[0]
        q = qs[qid]
        gold = set(d["gold"])
        shown = gold & set(d["top_pages"])
        if not q["answerable"]:
            c = "ok: said not found" if d["abstained"] else "answered an unanswerable question"
        elif d["correct"]:
            c = "ok: correct" + ("" if (d["cited"] in gold) else " (cited another page)")
        elif not shown:
            c = "search miss"
        elif d["abstained"]:
            c = "false not found"
        else:
            c = "wrong reading"
        cats[c] += 1
        examples.setdefault(c, []).append({"qid": qid, "question": q["question_en"], "expected": q["answer"],
                                           "got": d["answer"], "gold": sorted(gold), "shown": d["top_pages"]})
    print(f"{group}: {len(rows)} questions")
    for c, n in cats.most_common():
        print(f"  {n:3}  {c}")
        if not c.startswith("ok"):
            for e in examples[c][:3]:
                print(f"       {e['qid']}: {e['question']}\n            expected: {e['expected']}\n"
                      f"            got: {e['got']}\n            gold {e['gold']} | shown {e['shown']}")
    dst = ROOT / "results" / "failures.json"
    allf = json.loads(dst.read_text(encoding="utf-8")) if dst.exists() else {}
    allf[group] = {"counts": dict(cats), "examples": examples}
    dst.write_text(json.dumps(allf, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
