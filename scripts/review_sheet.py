"""Make a review sheet for checking the question set by hand.

    python scripts/review_sheet.py     -> docs/question_review.csv (open in Excel / Google Sheets)

One row per question: the English and Hindi wording, our answer, the gold pages, and the words on each gold page
that the evidence pattern matched, so a reviewer can confirm the label without opening the PDF. Columns
`ok`, `fix_hindi` and `note` are for the reviewer; scripts/build_questions.py reads nothing from this file, so
fixes are copied back into it by hand.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    pages = {p["page_id"]: re.sub(r"\s+", " ", p["text_layer"])
             for p in map(json.loads, open(ROOT / "data" / "pages.jsonl", encoding="utf-8"))}
    qs = [json.loads(line) for line in open(ROOT / "data" / "questions" / "questions.jsonl", encoding="utf-8")]
    dst = ROOT / "docs" / "question_review.csv"
    dst.parent.mkdir(exist_ok=True)
    with open(dst, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["qid", "product", "question_en", "question_hi", "answerable", "our_answer", "gold_pages",
                    "evidence_on_page", "ok", "fix_hindi", "note"])
        for q in qs:
            snippets = []
            for pid in q["gold_pages"]:
                for rx in q["evidence"]:
                    m = re.search(rx, pages[pid], re.I | re.S)
                    if m:
                        s, e = max(0, m.start() - 250), min(len(pages[pid]), m.end() + 450)  # whole clause
                        snippets.append(f"[p{pid.split('#p')[1]}] ...{pages[pid][s:e]}...")
                        break
            w.writerow([q["qid"], q["product"], q["question_en"], q["question_hi"], "yes" if q["answerable"] else "NO",
                        q["answer"] or "(not stated in the policy: system must say NOT FOUND)",
                        " ".join("p" + p.split("#p")[1] for p in q["gold_pages"]), "\n".join(snippets), "", "", ""])
    print(f"wrote {dst.relative_to(ROOT)} ({len(qs)} questions)")


if __name__ == "__main__":
    main()
