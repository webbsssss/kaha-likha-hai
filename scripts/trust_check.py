"""Trust check: is Patram's answer really written on the page it cites? (the check the app shows as a badge)

    python scripts/trust_check.py

Uses kaha/trust.py, the same code the live app runs. Text available at run time only: the PDF text layer for digital
PDFs; for a photo, RapidOCR's text plus Patram's own card. Reported per pipeline: share of answers verified, accuracy
among verified answers, flagged answers that were wrong or right, and silent errors before and after the check
(wrong answers shown as verified, plus answers to unanswerable questions shown as verified).
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from kaha.metrics import fmt, mean_ci  # noqa: E402
from kaha.search import load_texts  # noqa: E402
from kaha.trust import verify  # noqa: E402
from score_answers import parse_reply  # noqa: E402


def main() -> None:
    scored = json.loads((ROOT / "results" / "answers_scored.json").read_text(encoding="utf-8"))
    qs = {q["qid"]: q for q in map(json.loads, open(ROOT / "data" / "questions" / "questions.jsonl", encoding="utf-8"))}
    recs = {}
    for f in sorted((ROOT / "results" / "kaggle").glob("*/answers.jsonl")):
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            recs.setdefault(r["job"], r)
    layer = load_texts("text_layer", "clean")
    ocr, card = load_texts("rapidocr", "photo"), load_texts("patram_card", "photo")
    r_ocr, r_card = load_texts("rapidocr", "real"), load_texts("patram_card", "real")
    groups, detail = defaultdict(list), []
    for d in scored["detail"]:
        qid, pipe, cond, lang = d["job"].split("|")
        if qid not in qs or pipe not in ("P1", "F1") or cond not in ("clean", "photo", "real"):
            continue
        q, p = qs[qid], parse_reply(recs[d["job"]]["reply"])
        if d["abstained"]:
            status, c = "not found", {}
        else:
            pid = d["cited"] or ""
            if cond == "clean":
                page = layer.get(pid, "")
            elif cond == "real":
                page = r_ocr.get(pid, "") + "\n" + r_card.get(pid, "")
            else:
                page = ocr.get(pid, "") + "\n" + card.get(pid, "")
            c = verify(str(p.get("answer", "")), str(p.get("quote", "") or ""), page, digital=(cond == "clean"))
            status = "verified" if (pid and c["verified"]) else "check the page"
        groups[f"{pipe}|{cond}|{lang}"].append((q["answerable"], d["correct"], status))
        detail.append({"job": d["job"], "answerable": q["answerable"], "correct": d["correct"], "status": status, **c})
    print(f"{'pipeline':18} {'verified':>18} {'acc. verified':>20} {'flagged wrong':>14} {'flagged right':>14} "
          f"{'silent before':>14} {'silent after':>13}")
    out = {}
    for key, rows in sorted(groups.items()):
        ans = [r for r in rows if r[0]]
        verified = [r for r in ans if r[2] == "verified"]
        flagged = [r for r in ans if r[2] == "check the page"]
        before = [float((r[2] != "not found") and not r[1]) if r[0] else float(r[2] != "not found") for r in rows]
        after = [float(r[2] == "verified" and not r[1]) if r[0] else float(r[2] == "verified") for r in rows]
        row = {"answerable": len(ans), "verified_share": mean_ci([float(r[2] == "verified") for r in ans]),
               "accuracy_verified": mean_ci([float(r[1]) for r in verified]) if verified else None,
               "flagged_wrong": sum(1 for r in flagged if not r[1]), "flagged_right": sum(1 for r in flagged if r[1]),
               "silent_before": mean_ci(before), "silent_after": mean_ci(after)}
        out[key] = row
        print(f"{key:18} {fmt(row['verified_share']):>18} {fmt(row['accuracy_verified']) if verified else '-':>20} "
              f"{row['flagged_wrong']:>14} {row['flagged_right']:>14} {row['silent_before'][0] * 100:13.1f}% "
              f"{row['silent_after'][0] * 100:12.1f}%")
    dst = ROOT / "results" / "trust_check.json"
    dst.write_text(json.dumps({"summary": out, "detail": detail}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nwrote {dst.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
