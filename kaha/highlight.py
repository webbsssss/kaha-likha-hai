"""Draw a box around the words Patram quoted, on the page image, so the reader sees exactly where it is written.

Works for digital PDFs (uses the PDF's text positions). For a photo there are no text positions, so the page is
shown without a box.
"""
from __future__ import annotations

import re
from pathlib import Path


def _candidates(quote: str) -> list[str]:
    words = re.sub(r"\s+", " ", quote.replace("\\n", " ")).strip().split(" ")
    out = []
    for n in (14, 10, 7, 5, 4):
        if len(words) >= n:
            out.append(" ".join(words[:n]))
            out.append(" ".join(words[-n:]))
    if 0 < len(words) < 4:
        out.append(" ".join(words))
    return out


def highlight(pdf_path: str | Path, page_number: int, quote: str, max_side: int = 1600, dpi: int = 150):
    """Return (PIL image of the page with the quote boxed, found: bool)."""
    import pypdfium2 as pdfium
    from PIL import ImageDraw

    pdf = pdfium.PdfDocument(str(pdf_path))
    page = pdf[page_number - 1]
    w_pt, h_pt = page.get_size()
    scale = min(dpi / 72.0, max_side / max(w_pt, h_pt))
    image = page.render(scale=scale).to_pil().convert("RGB")
    tp = page.get_textpage()
    rects = []
    for cand in _candidates(quote or ""):
        searcher = tp.search(cand, match_case=False, match_whole_word=False)
        hit = searcher.get_next()
        if hit:
            start, count = hit
            # Extend from the first matched fragment to cover the whole quote where possible.
            full = len(re.sub(r"\s+", " ", quote))
            count = max(count, min(full, tp.count_chars() - start))
            n = tp.count_rects(start, count)
            rects = [tp.get_rect(i) for i in range(n)]
            searcher.close()
            break
        searcher.close()
    found = bool(rects)
    if found:
        overlay = image.copy()
        draw = ImageDraw.Draw(overlay)
        for left, bottom, right, top in rects:
            box = (left * scale - 3, (h_pt - top) * scale - 3, right * scale + 3, (h_pt - bottom) * scale + 3)
            draw.rectangle(box, fill=(255, 221, 0))
        image = __import__("PIL.Image", fromlist=["Image"]).blend(image, overlay, 0.35)
        draw = ImageDraw.Draw(image)
        for left, bottom, right, top in rects:
            draw.rectangle((left * scale - 3, (h_pt - top) * scale - 3, right * scale + 3, (h_pt - bottom) * scale + 3),
                           outline=(214, 40, 40), width=3)
    tp.close()
    page.close()
    pdf.close()
    return image, found
