"""Collect the headline numbers from results/*.json into results/headline.json (used by slides and the write-up).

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


def load(name: str) -> dict:
    f = R / name
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def main() -> None:
    reading, bm25, search, answers, speed = (load("reading_quality.json"), load("retrieval_bm25.json"),
                                             load("search_eval.json"), load("answers_scored.json"), load("speed.json"))
    t = answers.get("table", {})
    s = search.get("table", {})

    def ans(group: str, metric: str):
        return t.get(group, {}).get(metric)

    h = {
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
        "r3_card_photo": pct(bm25.get("results", {}).get("patram_card|photo|my_policy", {}).get("R@3")),
        "r3_hybrid_ocr_photo_en": pct(s.get("rapidocr|photo|my_policy|en|hybrid", {}).get("R@3")),
        "r3_hybrid_ocr_photo_hi": pct(s.get("rapidocr|photo|my_policy|hi|hybrid", {}).get("R@3")),
        "r3_hybrid_ocr_photo_hi2en": pct(s.get("rapidocr|photo|my_policy|hi2en|hybrid", {}).get("R@3")),
        "r3_fused_photo_en": pct(s.get("fused|photo|my_policy|en|hybrid", {}).get("R@3")),
        "r3_fused_photo_hi": pct(s.get("fused|photo|my_policy|hi|hybrid", {}).get("R@3")),
        "r3_fused_photo_hi2en": pct(s.get("fused|photo|my_policy|hi2en|hybrid", {}).get("R@3")),
        "r3_fused_clean_en": pct(s.get("fused|clean|my_policy|en|hybrid", {}).get("R@3")),
        "img_photo_correct": pct(ans("insurance|F1|photo|en", "correct")),
        "ocr_photo_correct": pct(ans("insurance|F2|photo|en", "correct")),
        "img_photo_hi_correct": pct(ans("insurance|F1|photo|hi2en", "correct")),
        "img_photo_abstain": pct(ans("insurance|F1|photo|en", "abstain_ok")),
        "ocr_photo_abstain": pct(ans("insurance|F2|photo|en", "abstain_ok")),
        "img_photo_silent": pct(ans("insurance|F1|photo|en", "silent_error")),
        "ocr_photo_silent": pct(ans("insurance|F2|photo|en", "silent_error")),
        "img_clean_correct": pct(ans("insurance|P1|clean|en", "correct")),
        "txt_clean_correct": pct(ans("insurance|P3|clean|en", "correct")),
        "img_clean_abstain": pct(ans("insurance|P1|clean|en", "abstain_ok")),
        "img_clean_cited": pct(ans("insurance|P1|clean|en", "cited_ok")),
        "mmlb_img_correct": pct(ans("MMLongBench|P1|mmlb|en", "correct")),
        "mmlb_txt_correct": pct(ans("MMLongBench|P3|mmlb|en", "correct")),
        "mmlb_img_abstain": pct(ans("MMLongBench|P1|mmlb|en", "abstain_ok")),
        "mmlb_txt_abstain": pct(ans("MMLongBench|P3|mmlb|en", "abstain_ok")),
        "card_s_per_page": f"{speed.get('card|clean', {}).get('seconds_per_page', 0):.0f}",
        "md_s_per_page": f"{speed.get('markdown|clean', {}).get('seconds_per_page', 0):.0f}",
        "card_tokens": f"{speed.get('card|clean', {}).get('new_tokens', 0):.0f}",
        "md_tokens": f"{speed.get('markdown|clean', {}).get('new_tokens', 0):.0f}",
    }
    s_card = speed.get("card|clean", {}).get("seconds_per_page", 0)
    h["cost_per_1000"] = f"${1000 * s_card / 3600 * 0.70:.2f}"
    h["minutes_50_pages"] = f"{50 * s_card / 60:.0f}"
    h["ci"] = {k: ci(v) for k, v in {
        "img_photo_correct": ans("insurance|F1|photo|en", "correct"),
        "ocr_photo_correct": ans("insurance|F2|photo|en", "correct"),
        "img_clean_correct": ans("insurance|P1|clean|en", "correct"),
        "txt_clean_correct": ans("insurance|P3|clean|en", "correct"),
    }.items()}
    (R / "headline.json").write_text(json.dumps(h, indent=1, ensure_ascii=False), encoding="utf-8")
    for k, v in h.items():
        if k != "ci":
            print(f"{k:28} {v}")
    print(json.dumps(h["ci"], indent=1))


if __name__ == "__main__":
    main()
