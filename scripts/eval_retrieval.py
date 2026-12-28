"""RQ1: which reading of a page makes the best search index, on clean PDFs and on phone photos?

    python scripts/eval_retrieval.py

For every answerable question, rank pages with BM25 over each reader's text and check whether a gold page is
in the top k. Two settings:
    my_policy   the user picked their policy: search only that policy's pages, query = the question
    library     search all 281 pages of all 7 documents, query = product name + question
Writes results/retrieval_bm25.json and prints a table with 95% bootstrap intervals.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kahaan.metrics import fmt, mean_ci, paired_diff_ci, recall_at, reciprocal_rank  # noqa: E402
from kahaan.search import BM25, load_texts, pages  # noqa: E402

READERS = [("text_layer", "clean"), ("rapidocr", "clean"), ("patram_card", "clean"),
           ("rapidocr", "photo"), ("patram_card", "photo")]


def questions() -> list[dict]:
    return [json.loads(line) for line in open(ROOT / "data" / "questions" / "questions.jsonl", encoding="utf-8")]


def rank_all(texts: dict[str, str], qs: list[dict], mode: str, field: str = "question_en") -> dict[str, list[str]]:
    all_ids = [p["page_id"] for p in pages()]
    index = BM25({pid: texts.get(pid, "") for pid in all_ids})
    out = {}
    for q in qs:
        if mode == "library":
            out[q["qid"]] = index.rank(f"{q['product']} {q[field]}")
        else:
            allowed = {pid for pid in all_ids if pid.split("#")[0] in q["docs"]}
            out[q["qid"]] = index.rank(q[field], allowed)
    return out


def main() -> None:
    qs = [q for q in questions() if q["answerable"]]
    n_pages = len(pages())
    results, per_q = {}, {}
    print(f"{len(qs)} answerable questions, {n_pages} pages\n")
    print(f"{'reader':22} {'cond':6} {'mode':10} {'cover':>6}  {'R@1':>20} {'R@3':>20} {'R@5':>20} {'MRR@10':>20}")
    for reader, cond in READERS:
        texts = load_texts(reader, cond)
        cover = sum(1 for v in texts.values() if v.strip()) / n_pages
        if cover == 0:
            print(f"{reader:22} {cond:6} (no reads yet)")
            continue
        for mode in ("my_policy", "library"):
            ranks = rank_all(texts, qs, mode)
            m = {}
            for k in (1, 3, 5):
                m[f"R@{k}"] = [recall_at(ranks[q["qid"]], set(q["gold_pages"]), k) for q in qs]
            m["MRR@10"] = [reciprocal_rank(ranks[q["qid"]], set(q["gold_pages"])) for q in qs]
            key = f"{reader}|{cond}|{mode}"
            per_q[key] = m
            results[key] = {"reader": reader, "condition": cond, "mode": mode, "coverage": round(cover, 3),
                            **{k: mean_ci(v) for k, v in m.items()},
                            "top5": {q["qid"]: ranks[q["qid"]][:5] for q in qs}}
            print(f"{reader:22} {cond:6} {mode:10} {cover:6.0%}  " + " ".join(f"{fmt(mean_ci(m[k])):>20}"
                                                                         for k in ("R@1", "R@3", "R@5", "MRR@10")))
    # Paired differences that answer the research question directly.
    pairs = [("patram_card|photo|my_policy", "rapidocr|photo|my_policy"),
             ("patram_card|photo|library", "rapidocr|photo|library"),
             ("patram_card|clean|my_policy", "text_layer|clean|my_policy"),
             ("patram_card|clean|library", "text_layer|clean|library")]
    diffs = {}
    print("\nPaired difference in R@3 (same questions), 95% bootstrap interval:")
    for a, b in pairs:
        if a in per_q and b in per_q:
            d = paired_diff_ci(per_q[a]["R@3"], per_q[b]["R@3"])
            diffs[f"{a} - {b}"] = d
            print(f"  {a:30} - {b:30}: {fmt(d)} points")
    dst = ROOT / "results" / "retrieval_bm25.json"
    dst.write_text(json.dumps({"n_questions": len(qs), "results": results, "paired_R@3": diffs}, indent=1),
                   encoding="utf-8")
    print(f"\nwrote {dst.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
