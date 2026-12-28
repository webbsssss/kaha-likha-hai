"""Is an answer really written on the page it cites? Checks that need no extra model call.

Digital PDF (exact text layer): Patram's quote must be on the page and every number in the answer must be on it.
Photo (no text layer, only OCR + Patram's card): every number in the answer must be on the page; an answer without
numbers must come with a quote. OCR garbles photographed lines too much to match whole quotes.
"""
from __future__ import annotations

import re

try:
    from rapidfuzz import fuzz

    def _partial(a: str, b: str) -> float:
        return fuzz.partial_ratio(a, b)
except ImportError:  # the check must never break an answer: fall back to the standard library
    from difflib import SequenceMatcher

    def _partial(a: str, b: str) -> float:
        if not a or not b:
            return 0.0
        m = SequenceMatcher(None, b, a, autojunk=False).find_longest_match(0, len(b), 0, len(a))
        window = b[max(0, m.a - m.b): max(0, m.a - m.b) + len(a)]
        return 100.0 * SequenceMatcher(None, window, a, autojunk=False).ratio()

QUOTE_MIN = 90


def squash(s: str) -> str:
    s = s.lower().replace("\\n", " ")
    s = re.sub(r"(?<=\d),(?=\d)", "", s)
    return re.sub(r"[^a-z0-9%]", "", s)


def numbers(s: str) -> set[str]:
    s = re.sub(r"(?<=\d),(?=\d)", "", s)
    return {n.lstrip("0") or "0" for n in re.findall(r"\d+(?:\.\d+)?", s)}


def quote_on_page(quote: str, page: str) -> bool:
    q, p = squash(quote), squash(page)
    if len(q) < 8:
        return False
    return q in p or _partial(q, p) >= QUOTE_MIN


def verify(answer: str, quote: str, page_text: str, digital: bool) -> dict:
    """Returns {"verified": bool, "quote_on_page": bool, "numbers_on_page": bool}."""
    nums_ok = all(n in numbers(page_text) for n in numbers(answer))
    q_ok = quote_on_page(quote, page_text)
    if digital:
        ok = q_ok and nums_ok
    elif re.search(r"\d", answer):
        ok = nums_ok
    else:
        ok = q_ok or bool(quote.strip())
    return {"verified": ok, "quote_on_page": q_ok, "numbers_on_page": nums_ok}
