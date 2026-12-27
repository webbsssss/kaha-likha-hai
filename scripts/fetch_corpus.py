"""Download the public policy documents listed in data/corpus.json.

The PDFs are not stored in git. This script fetches them into data/pdfs/,
checks or records their sha256, and prints page counts, so anyone can rebuild
the same corpus.

    python scripts/fetch_corpus.py            # download and verify
    python scripts/fetch_corpus.py --record   # write sha256 values into corpus.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "corpus.json"
PDF_DIR = ROOT / "data" / "pdfs"
HEADERS = {"User-Agent": "Mozilla/5.0 (research corpus fetcher; kahaan-likha-hai)"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def page_count(path: Path) -> int:
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(path))
    try:
        return len(pdf)
    finally:
        pdf.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", action="store_true", help="store sha256 and page counts in corpus.json")
    args = ap.parse_args()

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    failed = 0
    total_pages = 0
    for doc in manifest["documents"]:
        dst = PDF_DIR / f"{doc['doc_id']}.pdf"
        if not dst.exists():
            try:
                r = requests.get(doc["url"], headers=HEADERS, timeout=120)
                r.raise_for_status()
                if not r.content.startswith(b"%PDF"):
                    raise ValueError(f"not a PDF (content-type {r.headers.get('content-type')})")
                dst.write_bytes(r.content)
            except Exception as e:  # keep going; report at the end
                print(f"FAIL  {doc['doc_id']}: {e}")
                failed += 1
                continue
        digest = sha256(dst)
        pages = page_count(dst)
        total_pages += pages
        expected = doc.get("sha256")
        status = "ok" if expected in (None, digest) else "CHANGED"
        if status == "CHANGED":
            failed += 1
        print(f"{status:7} {doc['doc_id']:32} {pages:4d} pages  {dst.stat().st_size / 1e6:6.2f} MB  {digest[:12]}")
        if args.record:
            doc["sha256"], doc["pages"] = digest, pages
    print(f"total pages: {total_pages}")
    if args.record:
        MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print("recorded sha256 and page counts in", MANIFEST.relative_to(ROOT))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
