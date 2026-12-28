"""How much of a page does each reader recover, on clean renders and on phone photos?

    python scripts/eval_reading.py

Reference: the PDF's own text layer (what the insurer typed). For each reader and condition:
  WER            word error rate of a full transcription against the text layer (lower is better)
  numbers kept   share of the page's numbers (amounts, percentages, days, months, clause numbers excluded when
                 they are a single digit) that appear in the reader's output; insurance answers are numbers
Patram's card is not a transcription, so only "numbers kept" applies to it; we report it separately.
All readers are compared on the same pages: the 62-page Markdown sample, plus all 281 pages where available.
Writes results/reading_quality.json.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kaha.metrics import fmt, mean_ci  # noqa: E402
from kaha.search import load_texts, pages  # noqa: E402


def words(text: str) -> list[str]:
    text = re.sub(r"[#*|`_>\-]{1,}", " ", text.lower())            # markdown syntax
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    return re.findall(r"[a-z]+|\d+(?:\.\d+)?", text)


def numbers(text: str) -> Counter:
    nums = [n for n in re.findall(r"\d+(?:\.\d+)?", re.sub(r"(?<=\d),(?=\d)", "", text))]
    return Counter(n for n in nums if len(n) > 1 or "." in n)


def wer(ref: list[str], hyp: list[str]) -> float:
    return Levenshtein.distance(ref, hyp) / max(len(ref), 1)


def number_recall(ref: Counter, hyp: Counter) -> float | None:
    total = sum(ref.values())
    if not total:
        return None
    return sum(min(c, hyp.get(n, 0)) for n, c in ref.items()) / total


def main() -> None:
    ref = {p["page_id"]: p["text_layer"] for p in pages()}
    readers = {(r, c): load_texts(r, c) for r in ("rapidocr", "patram_md", "patram_card") for c in ("clean", "photo")}
    sample = set(readers[("patram_md", "photo")]) & set(readers[("patram_md", "clean")])
    out = {}
    print(f"Markdown sample: {len(sample)} pages read by Patram in both conditions\n")
    print(f"{'reader':12} {'cond':6} {'pages':>5}  {'WER %':>20}  {'numbers kept %':>20}")
    for subset_name, subset in (("sample", sample), ("all", set(ref))):
        for (reader, cond), texts in readers.items():
            ids = sorted(i for i in subset if texts.get(i, "").strip())
            if not ids or (subset_name == "all" and reader == "patram_md"):
                continue
            w = [wer(words(ref[i]), words(texts[i])) for i in ids] if reader != "patram_card" else []
            nr = [x for x in (number_recall(numbers(ref[i]), numbers(texts[i])) for i in ids) if x is not None]
            key = f"{subset_name}|{reader}|{cond}"
            out[key] = {"pages": len(ids), "wer": mean_ci(w) if w else None, "number_recall": mean_ci(nr)}
            print(f"{reader:12} {cond:6} {len(ids):5}  {fmt(mean_ci(w)) if w else '-':>20}  "
                  f"{fmt(mean_ci(nr)):>20}   [{subset_name}]")
    # Real phone photos of printed pages: same pages, real photo vs our simulated photo vs clean render.
    real_ids = set(load_texts("rapidocr", "real"))
    if real_ids:
        # Numbers printed on at least half of a document's pages are header/footer small print (registration numbers,
        # address); "body" numbers leave them out.
        from collections import defaultdict as _dd

        per_doc = _dd(list)
        for pid, txt in ref.items():
            per_doc[pid.split("#")[0]].append(set(numbers(txt)))
        boiler = {d: {n for n in set().union(*s) if sum(n in x for x in s) >= len(s) / 2} for d, s in per_doc.items()}

        def body(pid, cnt):
            return Counter({n: v for n, v in cnt.items() if n not in boiler.get(pid.split("#")[0], set())})

        for reader in ("rapidocr", "patram_card"):
            for cond in ("real", "photo", "clean"):
                texts = readers.get((reader, cond)) or load_texts(reader, cond)
                ids = sorted(i for i in real_ids if texts.get(i, "").strip())
                if not ids:
                    continue
                w = [wer(words(ref[i]), words(texts[i])) for i in ids] if reader != "patram_card" else []
                nr = [x for x in (number_recall(numbers(ref[i]), numbers(texts[i])) for i in ids) if x is not None]
                nb = [x for x in (number_recall(body(i, numbers(ref[i])), numbers(texts[i])) for i in ids) if x is not None]
                out[f"real|{reader}|{cond}"] = {"pages": len(ids), "wer": mean_ci(w) if w else None,
                                                "number_recall": mean_ci(nr), "number_recall_body": mean_ci(nb)}
                print(f"{reader:12} {cond:6} {len(ids):5}  {fmt(mean_ci(w)) if w else '-':>20}  "
                      f"{fmt(mean_ci(nr)):>20}   body {fmt(mean_ci(nb)):>20}   [pages with a real photo]")
    dst = ROOT / "results" / "reading_quality.json"
    dst.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\nwrote {dst.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
