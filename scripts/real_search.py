import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ranks = {}
for f in sorted((ROOT / "results").glob("**/rankings.json")):
    ranks.update(json.loads(f.read_text(encoding="utf-8")))
qs = {q["qid"]: q for q in map(json.loads, open(ROOT / "data/questions/questions.jsonl", encoding="utf-8"))}
real = {json.loads(line)["page_id"] for line in open(ROOT / "data/real_photos/pages.jsonl", encoding="utf-8")}
ids = [k for k, q in qs.items() if q["answerable"] and q["gold_pages"] and set(q["gold_pages"]) <= real
       and f"fused|real|{k}|en|my_policy" in ranks]
out = {}
for cond in ("real", "photo", "clean"):
    for lang in ("en", "hi2en"):
        hits = [bool(set(ranks[f"fused|{cond}|{k}|{lang}|my_policy"]["hybrid"][:3]) & set(qs[k]["gold_pages"]))
                for k in ids if f"fused|{cond}|{k}|{lang}|my_policy" in ranks]
        if hits:
            out[f"{cond}|{lang}"] = [sum(hits), len(hits)]
            print(f"fused {cond:5} {lang:5}: right page in top 3 for {sum(hits)}/{len(hits)}")
(ROOT / "results" / "real_search.json").write_text(json.dumps({"questions": ids, "top3": out}, indent=1),
                                                   encoding="utf-8")
