"""Render every corpus page, make its phone-photo copy, and write data/pages.jsonl.

    python scripts/prepare_pages.py

Outputs (not in git, rebuilt from data/corpus.json):
    data/pages/clean/<doc_id>/pNNN.png   rendered page
    data/pages/photo/<doc_id>/pNNN.jpg   simulated phone photo of the printed page
    data/pages.jsonl                     one row per page: ids, image paths, text layer
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kahaan.degrade import phone_photo  # noqa: E402
from kahaan.pages import render_pdf  # noqa: E402


def main() -> None:
    manifest = json.loads((ROOT / "data" / "corpus.json").read_text(encoding="utf-8"))
    clean_dir = ROOT / "data" / "pages" / "clean"
    photo_dir = ROOT / "data" / "pages" / "photo"
    rows = []
    for doc in manifest["documents"]:
        pdf = ROOT / "data" / "pdfs" / f"{doc['doc_id']}.pdf"
        pages = render_pdf(pdf, clean_dir, doc["doc_id"], ROOT)
        (photo_dir / doc["doc_id"]).mkdir(parents=True, exist_ok=True)
        for p in pages:
            rgb = np.asarray(Image.open(ROOT / p.image_path).convert("RGB"))
            jpeg, params = phone_photo(rgb, p.doc_id, p.page)
            photo_path = photo_dir / p.doc_id / f"p{p.page:03d}.jpg"
            photo_path.write_bytes(jpeg)
            rows.append({
                "page_id": f"{p.doc_id}#p{p.page}",
                "doc_id": p.doc_id,
                "page": p.page,
                "clean_image": p.image_path,
                "photo_image": photo_path.relative_to(ROOT).as_posix(),
                "width": p.width,
                "height": p.height,
                "photo_params": params,
                "text_layer": p.text_layer,
            })
        words = sum(len(r["text_layer"].split()) for r in rows if r["doc_id"] == doc["doc_id"])
        empty = sum(1 for r in rows if r["doc_id"] == doc["doc_id"] and len(r["text_layer"]) < 30)
        print(f"{doc['doc_id']:32} {len(pages):3d} pages  {words:6d} words in text layer  {empty} near-empty pages")
    out = ROOT / "data" / "pages.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} pages to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
