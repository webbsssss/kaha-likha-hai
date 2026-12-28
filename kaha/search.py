"""Page texts from each reader, and BM25 search over them.

Readers
    text_layer    the PDF's own text (exists only for the clean digital PDF; a photo has no text layer)
    rapidocr      classic OCR (PP-OCR models, CPU)
    patram_card   Patram 1.5 OCR 3.0 "card": topics, facts with their labels, unclear parts
    patram_md     Patram 1.5 full-page Markdown (official parsing prompt; run on a sample of pages)
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STOP = set("""a an and are as at be by for from has have if in into is it its of on or that the their this to was
were will with which who what when where how do does i my me can any all not no shall under per such than then
there these those we you your our us he she they them his her be been being""".split())


def pages() -> list[dict]:
    return [json.loads(line) for line in open(ROOT / "data" / "pages.jsonl", encoding="utf-8")]


def _gpu_reads(task: str, condition: str) -> dict[str, str]:
    """Patram reads from every Kaggle/HF run folder under results/ (first one found wins per page)."""
    out: dict[str, str] = {}
    for base in sorted((ROOT / "results").glob("**/reads")):
        if "smoke" in base.as_posix():      # the smoke test used the same prompt on 4 pages; full runs only
            continue
        folder = base / task / condition
        if not folder.exists():
            continue
        for f in sorted(folder.rglob("p*.json")):
            rec = json.loads(f.read_text(encoding="utf-8"))
            out.setdefault(rec["page_id"], rec["text"])
    return out


def load_texts(reader: str, condition: str) -> dict[str, str]:
    if reader == "text_layer":
        if condition != "clean":
            return {}
        return {p["page_id"]: p["text_layer"] for p in pages()}
    if reader == "rapidocr":
        if condition == "real":      # real phone photos (scripts/real_photos_prepare.py)
            f = ROOT / "data" / "real_photos" / "pages.jsonl"
            return {r["page_id"]: r["ocr"] for r in map(json.loads, open(f, encoding="utf-8"))} if f.exists() else {}
        f = ROOT / "results" / "reads" / f"rapidocr_{condition}.jsonl"
        return {r["page_id"]: r["text"] for r in map(json.loads, open(f, encoding="utf-8"))} if f.exists() else {}
    if reader == "patram_card":
        return _gpu_reads("card", condition)
    if reader == "patram_md":
        return _gpu_reads("markdown", condition)
    raise ValueError(reader)


def tokenize(text: str) -> list[str]:
    text = text.lower().replace("\u20b9", " rs ")
    text = re.sub(r"(?<=\d),(?=\d)", "", text)          # 40,000 -> 40000 ; 2,50,000 -> 250000
    toks = re.findall(r"[a-z]+|\d+(?:\.\d+)?", text)
    out = []
    for t in toks:
        if t in STOP or (len(t) == 1 and not t.isdigit()):
            continue
        if len(t) > 4 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]                                     # light plural folding: diseases -> disease
        out.append(t)
    return out


class BM25:
    def __init__(self, docs: dict[str, str], k1: float = 1.5, b: float = 0.75):
        self.ids = list(docs)
        self.tfs = [Counter(tokenize(docs[i])) for i in self.ids]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.avg = sum(self.lens) / max(len(self.lens), 1)
        df = Counter(t for tf in self.tfs for t in tf)
        n = len(self.ids)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}
        self.k1, self.b = k1, b

    def scores(self, query: str) -> dict[str, float]:
        q = tokenize(query)
        res = {}
        for i, (tf, ln) in enumerate(zip(self.tfs, self.lens)):
            s = 0.0
            for t in q:
                f = tf.get(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * ln / self.avg))
            res[self.ids[i]] = s
        return res

    def rank(self, query: str, allowed: set[str] | None = None) -> list[str]:
        sc = self.scores(query)
        ids = [i for i in self.ids if allowed is None or i in allowed]
        return sorted(ids, key=lambda i: -sc[i])


def rrf(rankings: list[list[str]], k: int = 60) -> list[str]:
    """Reciprocal rank fusion of several rankings of the same items."""
    score: dict[str, float] = {}
    for ranking in rankings:
        for r, item in enumerate(ranking):
            score[item] = score.get(item, 0.0) + 1.0 / (k + r + 1)
    return sorted(score, key=lambda i: -score[i])
