"""Find the pages of a document that mention a topic (used to write gold labels).

    python scripts/find.py <doc_id> "<regex>" [--context 220]
    python scripts/find.py all "<regex>"
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("doc_id")
    ap.add_argument("pattern")
    ap.add_argument("--context", type=int, default=220)
    ap.add_argument("--max", type=int, default=8, help="max hits per page")
    a = ap.parse_args()
    rx = re.compile(a.pattern, re.IGNORECASE)
    for line in open(ROOT / "data" / "pages.jsonl", encoding="utf-8"):
        p = json.loads(line)
        if a.doc_id != "all" and p["doc_id"] != a.doc_id:
            continue
        text = p["text_layer"].replace("\n", " ")
        hits = list(rx.finditer(text))[: a.max]
        for m in hits:
            s, e = max(0, m.start() - a.context), min(len(text), m.end() + a.context)
            print(f"[{p['doc_id']} p{p['page']}] ...{text[s:e]}...")
        if hits:
            print()


if __name__ == "__main__":
    main()
