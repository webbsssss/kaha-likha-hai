"""Scorer audit: 40 randomly sampled answers (seed 2026) re-read one by one against the question and the policy text.

    python scripts/audit_scorer.py      -> docs/scorer_audit.csv and the agreement printed

The reading rule matches the scorer: would a person reading the answer and the quote shown with it get the right
fact (or, for an unanswerable question, be told it is not stated)? The automatic scorer's verdicts come from
results/answers_scored.json, so this re-runs after any change to the scorer.
"""
from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

# job -> (reader verdict, note). Written by reading each reply; see the CSV for the question, expected and reply.
READ = {
    "AS16|F1|photo|en": (True, "unanswerable, said NOT_FOUND"),
    "SF14|F1|photo|en": (True, ""), "CS08|F1|photo|en": (True, ""), "CS09|F1|photo|en": (True, "unanswerable, NOT_FOUND"),
    "AS14|F1|photo|en": (False, "answer is on the page (refractive error excluded) but said NOT_FOUND"),
    "SF02|F1|photo|en": (True, ""), "NR11|F1|photo|en": (True, ""), "CS06|F1|photo|en": (True, ""),
    "NR14|F1|photo|en": (True, "unanswerable, NOT_FOUND"), "SF04|F1|photo|en": (True, ""),
    "AS01|F1|photo|en": (True, "answer gives the Rs 5,000 cap; the 2% part is in the quote shown with it"),
    "AS11|F1|photo|en": (False, "maternity exclusion is on the page but said NOT_FOUND"),
    "AS15|F1|photo|en": (True, "unanswerable, NOT_FOUND"), "SF10|F1|photo|en": (False, "said once; policy says 3 times"),
    "NR10|F1|photo|en": (True, "reply is malformed JSON but says yes, covered"), "AS07|F1|photo|en": (True, ""),
    "TM05|F1|photo|en": (True, ""), "CS10|F1|photo|en": (True, "unanswerable, NOT_FOUND"), "TM03|F1|photo|en": (True, ""),
    "CS01|F1|photo|en": (True, ""), "CS06|P1|clean|en": (True, ""), "SF14|P1|clean|en": (True, ""),
    "OS11|P1|clean|en": (True, "unanswerable, NOT_FOUND"), "NR08|P1|clean|en": (False, "said 2; policy says 3/5/10 times"),
    "SF06|P1|clean|en": (True, ""), "NR02|P1|clean|en": (True, ""), "NR03|P1|clean|en": (True, ""),
    "NR06|P1|clean|en": (True, ""), "CS09|P1|clean|en": (True, "unanswerable, NOT_FOUND"), "AS10|P1|clean|en": (True, ""),
    "MM047|P1|mmlb|en": (False, "gave a citation number, not the filing id and case number"),
    "MM022|P1|mmlb|en": (True, "unanswerable, NOT_FOUND"), "MM006|P1|mmlb|en": (False, "said 1; answer is 6"),
    "MM036|P1|mmlb|en": (False, "listed P-5 to P-26; only P-15 to P-18 are unmentioned"),
    "MM035|P1|mmlb|en": (False, "said 12; answer is 27"), "MM019|P1|mmlb|en": (False, "unanswerable, but it answered"),
    "MM054|P1|mmlb|en": (False, ""), "MM030|P1|mmlb|en": (True, ""), "MM010|P1|mmlb|en": (True, ""),
    "MM042|P1|mmlb|en": (False, "pages 13 and 14 are blacked out; said NOT_FOUND"),
}


def main() -> None:
    from score_answers import parse_reply

    scored = {d["job"]: d for d in json.loads((ROOT / "results" / "answers_scored.json").read_text(encoding="utf-8"))["detail"]}
    qs = {q["qid"]: q for q in map(json.loads, open(ROOT / "data" / "questions" / "questions.jsonl", encoding="utf-8"))}
    mq = {q["qid"]: q for q in map(json.loads, open(ROOT / "data" / "mmlb" / "questions.jsonl", encoding="utf-8"))}
    recs = {}
    for f in sorted((ROOT / "results" / "kaggle").glob("*/answers.jsonl")):
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            recs.setdefault(r["job"], r)
    # The sample is drawn the same way every time.
    rng = random.Random(2026)
    sample = []
    for key, n in (("F1|photo|en", 20), ("P1|clean|en", 10), ("P1|mmlb|en", 10)):
        items = [d for d in scored.values() if "|".join(d["job"].split("|")[1:]) == key]
        items.sort(key=lambda d: list(scored).index(d["job"]))
        sample += [d["job"] for d in rng.sample(items, n)]
    agree, rows = 0, []
    for job in sample:
        qid = job.split("|")[0]
        q = qs.get(qid) or mq.get(qid)
        auto = bool(scored[job]["correct"])
        human, note = READ[job]
        agree += auto == human
        rows.append([job, (q.get("question_en") or q.get("question")), q.get("answer"),
                     str(parse_reply(recs[job]["reply"]).get("answer", ""))[:300], auto, human, note])
    dst = ROOT / "docs" / "scorer_audit.csv"
    with open(dst, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["job", "question", "expected", "reply", "scorer_correct", "reader_correct", "note"])
        w.writerows(rows)
    print(f"scorer agrees with the reader on {agree}/{len(sample)} sampled answers -> {dst.relative_to(ROOT)}")
    (ROOT / "results" / "scorer_audit.json").write_text(json.dumps({"agree": agree, "n": len(sample)}), encoding="utf-8")


if __name__ == "__main__":
    main()
