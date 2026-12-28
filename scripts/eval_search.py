"""RQ2: Hindi questions over English policies. Also BM25 vs Param2-Embedding vs hybrid search, per reader.

    python scripts/eval_search.py      (reads results/**/rankings.json written by the GPU answer job)

Query variants:  en     the English question
                 hi     the Hindi question, searched as is (Param2 is multilingual; BM25 sees only the Latin words)
                 hi2en  the Hindi question translated to English by IndicTrans2, then searched
Methods: bm25, dense (Param2-Embedding-1.4B), hybrid (reciprocal rank fusion of the two).
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kaha.metrics import fmt, mean_ci, paired_diff_ci, recall_at  # noqa: E402


def main() -> None:
    files = sorted((ROOT / "results").glob("**/rankings.json"))
    if not files:
        print("no rankings.json yet (run the GPU answer job first)")
        return
    ranks = {}
    for f in files:
        ranks.update(json.loads(f.read_text(encoding="utf-8")))
    qs = {q["qid"]: q for q in map(json.loads, open(ROOT / "data" / "questions" / "questions.jsonl", encoding="utf-8"))}
    mq = {q["qid"]: q for q in map(json.loads, open(ROOT / "data" / "mmlb" / "questions.jsonl", encoding="utf-8"))}
    vals = defaultdict(list)
    real_f = ROOT / "data" / "real_photos" / "pages.jsonl"
    real_pages = {json.loads(line)["page_id"] for line in open(real_f, encoding="utf-8")} if real_f.exists() else set()
    for key, r in ranks.items():
        reader, cond, qid, lang, mode = key.split("|")
        q = qs.get(qid) or mq.get(qid)
        if not q or not q["answerable"] or not q["gold_pages"]:
            continue
        if cond == "real" and (mode != "my_policy" or not set(q["gold_pages"]) <= real_pages):
            continue          # only the photographed pages of one policy exist as real photos
        gold = set(q["gold_pages"])
        for method in ("bm25", "dense", "hybrid"):
            if r.get(method):
                for k in (1, 3):
                    vals[(reader, cond, mode, lang, method, k)].append((qid, recall_at(r[method], gold, k)))
    print(f"{'reader':12} {'cond':6} {'mode':10} {'lang':6} {'method':7} {'n':>3} {'R@1':>20} {'R@3':>20}")
    table = {}
    for key in sorted({k[:5] for k in vals}):
        r1 = [v for _, v in sorted(vals[key + (1,)])]
        r3 = [v for _, v in sorted(vals[key + (3,)])]
        table["|".join(key)] = {"n": len(r3), "R@1": mean_ci(r1), "R@3": mean_ci(r3)}
        print(f"{key[0]:12} {key[1]:6} {key[2]:10} {key[3]:6} {key[4]:7} {len(r3):>3} {fmt(mean_ci(r1)):>20} "
              f"{fmt(mean_ci(r3)):>20}")

    def series(key):
        return dict(vals.get(key, []))

    comparisons = [
        ("Hindi as is vs English (hybrid, cards, photos)", ("patram_card", "photo", "my_policy", "hi", "hybrid", 3),
         ("patram_card", "photo", "my_policy", "en", "hybrid", 3)),
        ("Hindi translated vs English (hybrid, cards, photos)", ("patram_card", "photo", "my_policy", "hi2en", "hybrid", 3),
         ("patram_card", "photo", "my_policy", "en", "hybrid", 3)),
        ("Hybrid vs BM25 (English, cards, photos)", ("patram_card", "photo", "my_policy", "en", "hybrid", 3),
         ("patram_card", "photo", "my_policy", "en", "bm25", 3)),
        ("Cards vs OCR text (hybrid, English, photos)", ("patram_card", "photo", "my_policy", "en", "hybrid", 3),
         ("rapidocr", "photo", "my_policy", "en", "hybrid", 3)),
        ("Cards vs PDF text layer (hybrid, English, clean)", ("patram_card", "clean", "my_policy", "en", "hybrid", 3),
         ("text_layer", "clean", "my_policy", "en", "hybrid", 3)),
    ]
    diffs = {}
    print("\nPaired differences in R@3, 95% bootstrap interval (same questions):")
    for name, a, b in comparisons:
        sa, sb = series(a), series(b)
        common = sorted(set(sa) & set(sb))
        if common:
            d = paired_diff_ci([sa[q] for q in common], [sb[q] for q in common])
            diffs[name] = {"n": len(common), "diff": d}
            print(f"  {name:55} n={len(common):3}  {fmt(d)} points")
    dst = ROOT / "results" / "search_eval.json"
    dst.write_text(json.dumps({"table": table, "paired_R@3": diffs}, indent=1), encoding="utf-8")
    print(f"\nwrote {dst.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
