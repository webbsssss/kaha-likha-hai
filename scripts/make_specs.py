"""Write the read specs for the full Patram run.

    python scripts/make_specs.py

data/specs/cards.json      card reads for every page, clean and photo
data/specs/markdown.json   full Markdown for a fixed sample of 9 pages per document, clean and photo
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PER_DOC = 9


def sample_pages(rows: list[dict]) -> list[str]:
    """Evenly spaced pages from each document: deterministic, and it covers the front, middle and back."""
    by_doc = defaultdict(list)
    for r in rows:
        by_doc[r["doc_id"]].append(r)
    picked = []
    for doc, pages in by_doc.items():
        n = len(pages)
        k = min(PER_DOC, n)
        idx = sorted({round(i * (n - 1) / (k - 1)) for i in range(k)}) if k > 1 else [0]
        picked += [pages[i]["page_id"] for i in idx]
    return picked


def main() -> None:
    rows = [json.loads(line) for line in open(ROOT / "data" / "pages.jsonl", encoding="utf-8")]
    out = ROOT / "data" / "specs"
    out.mkdir(parents=True, exist_ok=True)
    cards = {"reads": [{"task": "card", "conditions": ["clean", "photo"], "pages": "all"}],
             "batch": {"card": 4}, "max_minutes": 330}
    sample = sample_pages(rows)
    markdown = {"reads": [{"task": "markdown", "conditions": ["photo", "clean"], "pages": sample}],
                "batch": {"markdown": 3}, "max_minutes": 330}
    (out / "cards.json").write_text(json.dumps(cards, indent=2), encoding="utf-8")
    (out / "markdown.json").write_text(json.dumps(markdown, indent=2), encoding="utf-8")
    print(f"cards: {len(rows)} pages x 2 conditions; markdown sample: {len(sample)} pages x 2 conditions")


if __name__ == "__main__":
    main()
