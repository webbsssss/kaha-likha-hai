"""Turn PDFs into page images and read their embedded text layer.

The text layer is what a PDF reader would copy and paste. We use it in two ways:
as a baseline reader for digital PDFs, and as the reference text when we measure
how well a reader recovers a photographed page.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

MAX_SIDE = 1600   # pixels on the long side of a rendered page
DPI = 150


@dataclass
class Page:
    doc_id: str
    page: int            # 1-based page number in the PDF
    image_path: str      # relative to the repository root
    width: int
    height: int
    text_layer: str


def render_pdf(pdf_path: Path, out_dir: Path, doc_id: str, root: Path) -> list[Page]:
    """Render every page of `pdf_path` to PNG under out_dir/doc_id/ and read its text layer."""
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(pdf_path))
    pages: list[Page] = []
    try:
        (out_dir / doc_id).mkdir(parents=True, exist_ok=True)
        for i in range(len(pdf)):
            page = pdf[i]
            w_pt, h_pt = page.get_size()
            scale = min(DPI / 72.0, MAX_SIDE / max(w_pt, h_pt))
            image = page.render(scale=scale).to_pil().convert("RGB")
            dst = out_dir / doc_id / f"p{i + 1:03d}.png"
            image.save(dst, optimize=True)
            textpage = page.get_textpage()
            text = clean_text(textpage.get_text_bounded())
            textpage.close()
            page.close()
            pages.append(Page(doc_id, i + 1, dst.relative_to(root).as_posix(), image.width, image.height, text))
    finally:
        pdf.close()
    return pages


def clean_text(text: str) -> str:
    """Normalise a text layer: unicode NFKC (splits ligatures), unify line breaks, drop empty runs."""
    text = unicodedata.normalize("NFKC", text or "")
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()
