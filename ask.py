"""Ask a question about your own document. Needs a CUDA GPU (one 20 GB+ card, or Kaggle's 2x T4).

    python ask.py --pdf policy.pdf --question "What is the waiting period for cataract?"
    python ask.py --photos p1.jpg p2.jpg --question "मोतियाबिंद के लिए कितना कवर है?"
    python ask.py --pdf https://example.org/policy.pdf --question "..." --json

Prints the answer, the page it is written on and the exact quote, or says the document does not state it.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def main() -> int:
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--pdf", help="path or URL of a PDF")
    src.add_argument("--photos", nargs="+", help="photos of the pages, in order")
    ap.add_argument("--question", "-q", action="append", required=True, help="repeat to ask several questions")
    ap.add_argument("--no-translate", action="store_true", help="skip IndicTrans2 (English questions only)")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    from PIL import Image

    from kahaan.pipeline import Pipeline

    pipe = Pipeline.load(translate=not a.no_translate)
    if a.pdf:
        path = a.pdf
        if path.startswith(("http://", "https://")):
            import requests

            r = requests.get(path, timeout=120, headers={"User-Agent": "Mozilla/5.0"})
            r.raise_for_status()
            path = str(Path(tempfile.mkdtemp()) / "document.pdf")
            Path(path).write_bytes(r.content)
        pages = pipe.add_pdf(path)
    else:
        pages = pipe.add_images([Image.open(p).convert("RGB") for p in a.photos], "photos")
    print(f"read {len(pages)} pages with Patram 1.5", file=sys.stderr)
    for q in a.question:
        res = pipe.ask(q)
        if a.json:
            print(json.dumps({k: v for k, v in res.items() if k != "cited_image"}, ensure_ascii=False))
        elif res["found"]:
            print(f"\nQ: {q}\nA: {res['answer']}\n   written on page {res['cited_page'].split('#p')[1]}: "
                  f"\u201c{res['quote']}\u201d")
        else:
            print(f"\nQ: {q}\nA: {res['answer']}\n   (searched pages "
                  f"{', '.join(p.split('#p')[1] for p in res['searched_pages'])})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
