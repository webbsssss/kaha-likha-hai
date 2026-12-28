"""Collect the headline numbers from results/*.json into results/headline.json (used by slides, write-up, README).

    python scripts/headline.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"


def pct(m) -> str:
    return "n/a" if not m else f"{m[0] * 100:.0f}%"


def ci(m) -> str:
    return "n/a" if not m else f"{m[0] * 100:.1f}% [{m[1] * 100:.1f}, {m[2] * 100:.1f}]"


def pts(m) -> str:
    return "n/a" if not m else f"{m[0] * 100:+.1f} points [{m[1] * 100:+.1f}, {m[2] * 100:+.1f}]"


def load(name: str) -> dict:
    f = R / name
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def main() -> None:
    reading, bm25, search, answers, speed = (load("reading_quality.json"), load("retrieval_bm25.json"),
                                             load("search_eval.json"), load("answers_scored.json"), load("speed.json"))
    t = answers.get("table", {})
    paired = answers.get("paired", {})
    s = search.get("table", {})

    def a(group: str, metric: str):
        return t.get(group, {}).get(metric)

    same = "insurance|F1|photo|en" in t and "insurance|F2|photo|en" in t
    photo_img, photo_ocr = ("insurance|F1|photo|en", "insurance|F2|photo|en") if same else \
        ("insurance|P1|photo|en", "insurance|P2|photo|en")
    photo_pair = "photo, same pages: image vs OCR text" if same else "photo, each with its own search: image vs OCR text"
    hindi = "insurance|F1|photo|hi2en" if "insurance|F1|photo|hi2en" in t else "insurance|P1|photo|hi2en"
    hindi_pair = "photo: Hindi (translated) vs English question" if "insurance|F1|photo|hi2en" in t else \
        "photo, card search: Hindi (translated) vs English"
    pair = lambda name, metric="correct": paired.get(name, {}).get(metric, {}).get("diff")  # noqa: E731
    h = {
        "photo_comparison": "same 3 pages" if same else "each with its own search",
        "ocr_wer_clean": pct(reading.get("all|rapidocr|clean", {}).get("wer")),
        "ocr_wer_photo": pct(reading.get("all|rapidocr|photo", {}).get("wer")),
        "ocr_nums_clean": pct(reading.get("all|rapidocr|clean", {}).get("number_recall")),
        "ocr_nums_photo": pct(reading.get("all|rapidocr|photo", {}).get("number_recall")),
        "md_nums_clean": pct(reading.get("sample|patram_md|clean", {}).get("number_recall")),
        "md_nums_photo": pct(reading.get("sample|patram_md|photo", {}).get("number_recall")),
        "md_wer_photo": pct(reading.get("sample|patram_md|photo", {}).get("wer")),
        "ocr_nums_photo_sample": pct(reading.get("sample|rapidocr|photo", {}).get("number_recall")),
        "ocr_wer_photo_sample": pct(reading.get("sample|rapidocr|photo", {}).get("wer")),
        "r3_text_clean": pct(bm25.get("results", {}).get("text_layer|clean|my_policy", {}).get("R@3")),
        "r3_ocr_photo": pct(bm25.get("results", {}).get("rapidocr|photo|my_policy", {}).get("R@3")),
        "r3_card_clean": pct(bm25.get("results", {}).get("patram_card|clean|my_policy", {}).get("R@3")),
        "r3_card_photo": pct(bm25.get("results", {}).get("patram_card|photo|my_policy", {}).get("R@3")),
        "r3_hybrid_ocr_photo_en": pct(s.get("rapidocr|photo|my_policy|en|hybrid", {}).get("R@3")),
        "r3_fused_photo_en": pct(s.get("fused|photo|my_policy|en|hybrid", {}).get("R@3")),
        "r3_fused_photo_hi": pct(s.get("fused|photo|my_policy|hi|hybrid", {}).get("R@3")),
        "r3_fused_photo_hi2en": pct(s.get("fused|photo|my_policy|hi2en|hybrid", {}).get("R@3")),
        "r3_fused_clean_en": pct(s.get("fused|clean|my_policy|en|hybrid", {}).get("R@3")),
        "img_photo_correct": pct(a(photo_img, "correct")), "ocr_photo_correct": pct(a(photo_ocr, "correct")),
        "img_photo_abstain": pct(a(photo_img, "abstain_ok")), "ocr_photo_abstain": pct(a(photo_ocr, "abstain_ok")),
        "img_photo_silent": pct(a(photo_img, "silent_error")), "ocr_photo_silent": pct(a(photo_ocr, "silent_error")),
        "img_photo_cited": pct(a(photo_img, "cited_ok")),
        "photo_diff": pts(pair(photo_pair)), "photo_silent_diff": pts(pair(photo_pair, "silent_error")),
        "img_photo_hi_correct": pct(a(hindi, "correct")), "hindi_diff": pts(pair(hindi_pair)),
        "img_clean_correct": pct(a("insurance|P1|clean|en", "correct")),
        "txt_clean_correct": pct(a("insurance|P3|clean|en", "correct")),
        "ocr_clean_correct": pct(a("insurance|P2|clean|en", "correct")),
        "clean_diff": pts(pair("clean PDF: image vs PDF text layer")),
        "img_clean_abstain": pct(a("insurance|P1|clean|en", "abstain_ok")),
        "txt_clean_abstain": pct(a("insurance|P3|clean|en", "abstain_ok")),
        "img_clean_silent": pct(a("insurance|P1|clean|en", "silent_error")),
        "txt_clean_silent": pct(a("insurance|P3|clean|en", "silent_error")),
        "img_clean_cited": pct(a("insurance|P1|clean|en", "cited_ok")),
        "mmlb_img_correct": pct(a("MMLongBench|P1|mmlb|en", "correct")),
        "mmlb_txt_correct": pct(a("MMLongBench|P3|mmlb|en", "correct")),
        "mmlb_img_abstain": pct(a("MMLongBench|P1|mmlb|en", "abstain_ok")),
        "mmlb_txt_abstain": pct(a("MMLongBench|P3|mmlb|en", "abstain_ok")),
        "mmlb_diff": pts(pair("MMLongBench-Doc: image vs PDF text layer")),
        "card_s_per_page": f"{speed.get('card|clean', {}).get('seconds_per_page', 0):.0f}",
        "md_s_per_page": f"{speed.get('markdown|clean', {}).get('seconds_per_page', 0):.0f}",
        "card_tokens": f"{speed.get('card|clean', {}).get('new_tokens', 0):.0f}",
        "md_tokens": f"{speed.get('markdown|clean', {}).get('new_tokens', 0):.0f}",
        "answer_s": f"{t.get(photo_img, {}).get('seconds', 0):.0f}",
    }
    s_card = speed.get("card|clean", {}).get("seconds_per_page", 0)
    trust = load("trust_check.json").get("summary", {})
    audit = load("scorer_audit.json")
    tc, tp = trust.get("P1|clean|en", {}), trust.get("F1|photo|en", {})
    h["trust_clean_verified"] = pct(tc.get("verified_share"))
    h["trust_clean_acc"] = pct(tc.get("accuracy_verified"))
    h["trust_clean_silent"] = f"{pct(tc.get('silent_before'))} → {pct(tc.get('silent_after'))}"
    h["trust_photo_verified"] = pct(tp.get("verified_share"))
    h["trust_photo_acc"] = pct(tp.get("accuracy_verified"))
    h["trust_photo_silent"] = f"{pct(tp.get('silent_before'))} → {pct(tp.get('silent_after'))}"
    h["audit"] = f"{audit.get('agree', '?')}/{audit.get('n', '?')}"
    h["strict_img_photo"] = pct(a(photo_img, "correct_strict"))
    h["strict_ocr_photo"] = pct(a(photo_ocr, "correct_strict"))
    h["cost_per_1000"] = f"${1000 * s_card / 3600 * 0.70:.2f}"
    h["minutes_50_pages"] = f"{50 * s_card / 60:.0f}"
    h["ci"] = {"img_photo_correct": ci(a(photo_img, "correct")), "ocr_photo_correct": ci(a(photo_ocr, "correct")),
               "img_clean_correct": ci(a("insurance|P1|clean|en", "correct")),
               "txt_clean_correct": ci(a("insurance|P3|clean|en", "correct"))}
    # Real phone photos (a teammate photographed printed pages of one policy), when that run exists.
    rq = load("reading_quality.json")
    if "real|rapidocr|real" in rq:
        h["real_ocr_wer"] = pct(rq.get("real|rapidocr|real", {}).get("wer"))
        h["sim_ocr_wer_same"] = pct(rq.get("real|rapidocr|photo", {}).get("wer"))
        h["clean_ocr_wer_same"] = pct(rq.get("real|rapidocr|clean", {}).get("wer"))
        h["real_ocr_nums"] = pct(rq.get("real|rapidocr|real", {}).get("number_recall"))
        h["sim_ocr_nums_same"] = pct(rq.get("real|rapidocr|photo", {}).get("number_recall"))
        h["clean_ocr_nums_same"] = pct(rq.get("real|rapidocr|clean", {}).get("number_recall"))
        h["real_ocr_pages"] = rq.get("real|rapidocr|real", {}).get("pages")
        h["real_ocr_nums_body"] = pct(rq.get("real|rapidocr|real", {}).get("number_recall_body"))
        h["sim_ocr_nums_body"] = pct(rq.get("real|rapidocr|photo", {}).get("number_recall_body"))
        h["clean_ocr_nums_body"] = pct(rq.get("real|rapidocr|clean", {}).get("number_recall_body"))
    rs = load("real_search.json").get("top3", {})
    if rs:
        h["real_search"] = {k: f"{v[0]}/{v[1]}" for k, v in rs.items()}
    if "insurance|F1|real|en" in t:
        real_f = ROOT / "data" / "real_photos" / "pages.jsonl"
        h["real_pages"] = sum(1 for _ in open(real_f, encoding="utf-8")) if real_f.exists() else 0
        h["real_n"] = t["insurance|F1|real|en"]["n"]
        h["real_answerable"] = sum(1 for d in answers.get("detail", [])
                                   if d["job"].endswith("|F1|real|en") and d["answerable"])
        h["img_real_correct"] = pct(a("insurance|F1|real|en", "correct"))
        h["ocr_real_correct"] = pct(a("insurance|F2|real|en", "correct"))
        h["img_real_hi_correct"] = pct(a("insurance|F1|real|hi2en", "correct"))
        h["img_real_silent"] = pct(a("insurance|F1|real|en", "silent_error"))
        h["ocr_real_silent"] = pct(a("insurance|F2|real|en", "silent_error"))
        h["real_diff"] = pts(pair("real photos, same pages: image vs OCR text"))
        h["real_vs_sim"] = pts(pair("same questions: real photo vs simulated photo"))
        sim_ids = {d["job"].split("|")[0] for d in answers.get("detail", []) if d["job"].endswith("|F1|real|en")
                   and d["answerable"]}
        sim = [float(d["correct"]) for d in answers.get("detail", []) if d["job"].endswith("|F1|photo|en")
               and d["job"].split("|")[0] in sim_ids]
        h["img_sim_same_q"] = f"{100 * sum(sim) / len(sim):.0f}%" if sim else "n/a"
        tr = trust.get("F1|real|en", {})
        h["trust_real_verified"] = pct(tr.get("verified_share"))
        h["ci"]["img_real_correct"] = ci(a("insurance|F1|real|en", "correct"))
        h["ci"]["ocr_real_correct"] = ci(a("insurance|F2|real|en", "correct"))
    (R / "headline.json").write_text(json.dumps(h, indent=1, ensure_ascii=False), encoding="utf-8")
    for k, v in h.items():
        if k != "ci":
            print(f"{k:24} {v}")


if __name__ == "__main__":
    main()
