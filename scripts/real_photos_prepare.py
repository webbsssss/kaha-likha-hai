"""Prepare real phone photos of a printed policy for evaluation: orient, resize, OCR, and match each photo to its page.

    python scripts/real_photos_prepare.py --src "C:/path/to/photos" [--doc hdfc_arogya_sanjeevani_pw]

Writes data/real_photos/<doc>/NN.jpg and data/real_photos/pages.jsonl (page_id, image, ocr text, match score).
Which page is in which photo is found automatically: the photo's OCR text is compared with every page's PDF text
layer (token-set similarity), so photos can be in any order. Low-confidence or duplicate matches are printed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

EXT = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}


def main() -> None:
    from PIL import Image, ImageOps
    from rapidfuzz import fuzz

    from read_ocr import boxes_to_text

    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--doc", default="hdfc_arogya_sanjeevani_pw")
    ap.add_argument("--long-side", type=int, default=1600)
    a = ap.parse_args()
    try:
        from pillow_heif import register_heif_opener
        register_heif_opener()
    except ImportError:
        pass
    from rapidocr_onnxruntime import RapidOCR

    engine = RapidOCR()
    pages = {p["page"]: p["text_layer"] for p in map(json.loads, open(ROOT / "data" / "pages.jsonl", encoding="utf-8"))
             if p["doc_id"] == a.doc}
    out_dir = ROOT / "data" / "real_photos" / a.doc
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(f for f in Path(a.src).iterdir() if f.suffix.lower() in EXT)
    print(f"{len(files)} photos in {a.src}")
    rows = []
    for i, f in enumerate(files, 1):
        im = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
        scale = a.long_side / max(im.size)
        if scale < 1:
            im = im.resize((int(im.width * scale), int(im.height * scale)), Image.LANCZOS)
        dst = out_dir / f"{i:02d}.jpg"
        im.save(dst, quality=88)
        result, _ = engine(str(dst))
        text = boxes_to_text(result)
        scores = {n: fuzz.token_set_ratio(text.lower(), t.lower()) for n, t in pages.items()}
        best = max(scores, key=scores.get)
        second = max(v for k, v in scores.items() if k != best) if len(scores) > 1 else 0
        rows.append({"photo": f.name, "image": dst.relative_to(ROOT).as_posix(), "page": best,
                     "page_id": f"{a.doc}#p{best}", "match": round(scores[best], 1),
                     "margin": round(scores[best] - second, 1), "ocr": text})
        print(f"  {f.name:28} -> page {best:2d}  (similarity {scores[best]:.0f}, next best {second:.0f})")
    seen = {}
    for r in rows:
        seen.setdefault(r["page"], []).append(r["photo"])
    dups = {p: v for p, v in seen.items() if len(v) > 1}
    missing = sorted(set(pages) - set(seen))
    weak = [r["photo"] for r in rows if r["margin"] < 5]
    print(f"\npages covered: {len(seen)}/{len(pages)}; missing: {missing or 'none'}; duplicates: {dups or 'none'}; "
          f"weak matches: {weak or 'none'}")
    # Keep one photo per page (the best match) for the evaluation.
    best_rows = {}
    for r in rows:
        if r["page"] not in best_rows or r["match"] > best_rows[r["page"]]["match"]:
            best_rows[r["page"]] = r
    with open(ROOT / "data" / "real_photos" / "pages.jsonl", "w", encoding="utf-8") as fh:
        for p in sorted(best_rows):
            fh.write(json.dumps(best_rows[p], ensure_ascii=False) + "\n")
    print(f"wrote data/real_photos/pages.jsonl ({len(best_rows)} pages)")


if __name__ == "__main__":
    main()
