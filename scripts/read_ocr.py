"""Classic OCR baseline: RapidOCR (PP-OCR detection + recognition models on ONNX Runtime, CPU).

    python scripts/read_ocr.py --condition clean
    python scripts/read_ocr.py --condition photo

Writes results/reads/rapidocr_<condition>.jsonl, one row per page. Resumable:
pages already in the output file are skipped.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def boxes_to_text(result) -> str:
    """Order OCR boxes into lines (top to bottom, then left to right) and join them."""
    if not result:
        return ""
    items = []
    for box, text, _score in result:
        ys = [p[1] for p in box]
        xs = [p[0] for p in box]
        items.append(((min(ys) + max(ys)) / 2, min(xs), max(ys) - min(ys), text))
    items.sort(key=lambda t: (t[0], t[1]))
    median_h = statistics.median(h for _, _, h, _ in items) or 10
    lines, current, current_y = [], [], None
    for y, x, _h, text in items:
        if current_y is None or abs(y - current_y) <= 0.5 * median_h:
            current.append((x, text))
            current_y = y if current_y is None else (current_y + y) / 2
        else:
            lines.append(" ".join(t for _, t in sorted(current)))
            current, current_y = [(x, text)], y
    if current:
        lines.append(" ".join(t for _, t in sorted(current)))
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", choices=["clean", "photo"], required=True)
    args = ap.parse_args()

    from rapidocr_onnxruntime import RapidOCR

    engine = RapidOCR()
    pages = [json.loads(line) for line in open(ROOT / "data" / "pages.jsonl", encoding="utf-8")]
    out_path = ROOT / "results" / "reads" / f"rapidocr_{args.condition}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        done = {json.loads(line)["page_id"] for line in open(out_path, encoding="utf-8")}
    with open(out_path, "a", encoding="utf-8") as out:
        for i, p in enumerate(pages):
            if p["page_id"] in done:
                continue
            image = ROOT / p[f"{args.condition}_image"]
            t0 = time.perf_counter()
            result, _ = engine(str(image))
            seconds = time.perf_counter() - t0
            scores = [float(s) for _, _, s in (result or [])]
            row = {
                "page_id": p["page_id"], "reader": "rapidocr", "condition": args.condition,
                "text": boxes_to_text(result), "n_boxes": len(scores),
                "mean_conf": round(sum(scores) / len(scores), 4) if scores else None,
                "seconds": round(seconds, 2), "device": "cpu",
            }
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            if i % 20 == 0:
                print(f"{args.condition} {i + 1}/{len(pages)} {p['page_id']} {seconds:.1f}s", flush=True)
    print("done", out_path.relative_to(ROOT))


if __name__ == "__main__":
    main()
