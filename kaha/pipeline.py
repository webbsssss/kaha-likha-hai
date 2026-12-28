"""The live system: question in English or Hindi -> pages -> Patram's answer with the page, or "not written here".

Used by app.py (demo) and ask.py (command line). Needs a CUDA GPU (one 20 GB+ card in bf16, or two 16 GB T4s in fp16).

    from kaha.pipeline import Pipeline
    p = Pipeline.load()                         # Patram 1.5, Param2-Embedding, IndicTrans2 (both directions)
    p.add_pdf("policy.pdf")                     # or p.add_images([...]) for phone photos
    p.ask("मोतियाबिंद के लिए कितना कवर है?")
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

# Must be set before CUDA starts: lets PyTorch reuse freed blocks, so Param2 fits beside Patram on 16 GB cards.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from kaha.search import BM25, rrf  # noqa: E402
EMBED_BATCH = 4          # pages per Param2 call: keeps peak memory low next to Patram on a 16 GB T4

PATRAM = ("bharatgenai/Patram1.5-7B", "02bef1fe7f87ee19288aacca852a7314567e3d96")
PARAM2 = ("bharatgenai/Param2-Embedding-1.4B", "96ba7c9b464f438c46392ec3b8e7c2610d0a18f9")
INDIC_EN = ("ai4bharat/indictrans2-indic-en-dist-200M", "d66a2122ad6d28184f3dc3797b652bd80ae3f65f")
EN_INDIC = ("ai4bharat/indictrans2-en-indic-dist-200M", "2cfd0a20057756d756bf3e53528f492afc52f91a")

CARD_PROMPT = (
    "This is one page of a health insurance policy. Read it and reply in exactly this format, in English.\n"
    "TOPICS: the benefits, exclusions, definitions, conditions or procedures on this page, each with its "
    "clause number if printed, separated by semicolons.\n"
    "FACTS: one line per limit, amount, percentage, period, age or condition printed on this page, copied "
    "exactly with its label, for example: 1.3 Cataract: 25% of Sum Insured or Rs.40,000, whichever is lower, "
    "per eye.\n"
    "UNCLEAR: any part of the page that is blurred, cut off or unreadable, or none."
)
ANSWER_PROMPT = (
    "You are reading {n} pages of {what}, shown as Image 1 to Image {n}.\n"
    "Question: {question}\n"
    "Answer only from these pages. Reply with JSON only, in this form:\n"
    '{{"answer": "short answer with the exact limit, amount or period as printed", "image": 1, '
    '"quote": "the exact words on that page that support the answer"}}\n'
    'If these pages do not state the answer, reply exactly: {{"answer": "NOT_FOUND"}}'
)
DEVANAGARI = re.compile(r"[\u0900-\u097F]")
NUM_MASK = re.compile(r"(Rs\.?\s?[\d,]+(?:/-)?|₹\s?[\d,]+|\d[\d,]*(?:\.\d+)?\s?%|\d[\d,]*(?:\.\d+)?)")


@dataclass
class Page:
    page_id: str
    image: object                 # PIL image
    text: str = ""                # page text for search: PDF text layer, or classic OCR of a photo
    card: str = ""                # Patram 1.5's reading of the page (OCR 3.0 card)

    @property
    def search_text(self) -> str:
        return f"{self.card}\n{self.text}"


@dataclass
class Library:
    pages: list[Page] = field(default_factory=list)
    vecs: object = None
    bm25: BM25 | None = None


class Pipeline:
    def __init__(self, patram, processor, embedder, emb_tok, to_en, to_hi):
        self.patram, self.proc = patram, processor
        self.embedder, self.emb_tok = embedder, emb_tok
        self.to_en, self.to_hi = to_en, to_hi
        self.lib = Library()
        self.source_pdf: str | None = None

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, patram_path: str | None = None, param2_path: str | None = None,
             indic_en_path: str | None = None, en_indic_path: str | None = None, translate: bool = True):
        import torch
        from transformers import AutoModel, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

        token = os.environ.get("HF_TOKEN")
        n_gpu = torch.cuda.device_count()
        if not n_gpu:
            raise SystemExit("Patram needs a CUDA GPU (see README for Kaggle and cloud options)")
        dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16

        def src(path, repo):
            return (path, {}) if path else (repo[0], {"revision": repo[1], "token": token})

        p, kw = src(patram_path, PATRAM)
        proc = AutoProcessor.from_pretrained(p, trust_remote_code=True, **kw)
        extra = {}
        if n_gpu > 1:
            tot = [torch.cuda.mem_get_info(i)[1] / 2**30 for i in range(n_gpu)]
            extra["max_memory"] = {i: f"{int(tot[i] - (6 if i == 0 else 4.5))}GiB" for i in range(n_gpu)}
        patram = AutoModelForImageTextToText.from_pretrained(p, trust_remote_code=True, dtype=dtype,
                                                             device_map="auto", **extra, **kw).eval()

        def roomiest() -> str:
            free = [torch.cuda.mem_get_info(i)[0] for i in range(n_gpu)]
            return f"cuda:{max(range(n_gpu), key=lambda i: free[i])}"

        p, kw = src(param2_path, PARAM2)
        emb_tok = AutoTokenizer.from_pretrained(p, trust_remote_code=True, **kw)
        embedder = AutoModel.from_pretrained(p, trust_remote_code=True, dtype=torch.float16,
                                             **kw).to(roomiest()).eval()
        to_en = to_hi = None
        if translate:
            to_en = Translator(*src(indic_en_path, INDIC_EN), src_lang="hin_Deva", tgt_lang="eng_Latn",
                               device=roomiest())
            to_hi = Translator(*src(en_indic_path, EN_INDIC), src_lang="eng_Latn", tgt_lang="hin_Deva",
                               device=roomiest())
        return cls(patram, proc, embedder, emb_tok, to_en, to_hi)

    # ------------------------------------------------------------------ Patram calls
    def _generate(self, prompt: str, images: list, max_new_tokens: int) -> str:
        import torch

        content = [{"type": "image"} for _ in images] + [{"type": "text", "text": prompt}]
        text = self.proc.tokenizer.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                                       add_generation_prompt=True)
        inputs = self.proc(text=text, return_tensors="pt", **({"images": images} if images else {}))
        inputs = inputs.to(self.patram.get_input_embeddings().weight.device)
        with torch.inference_mode():
            out = self.patram.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.proc.post_process_image_text_to_text(out[:, inputs["input_ids"].shape[1]:])[0].strip()

    def read_card(self, image) -> str:
        return self._generate(CARD_PROMPT, [image], 1024)

    # ------------------------------------------------------------------ indexing
    def _embed(self, texts: list[str], query: bool):
        import numpy as np
        import torch

        kw = {"max_length": 128 if query else 1024, "dimensions": 1024}
        if query:
            kw["instruction"] = "Retrieve text based on user query."
        with torch.inference_mode():
            v = self.embedder.encode([t if t.strip() else " " for t in texts], self.emb_tok, **kw)
        return np.asarray(v.float().cpu(), dtype=np.float32)

    def index(self, pages: list[Page]) -> None:
        """Fused index, the best setting in our evaluation: BM25 over Patram's card + the page text,
        Param2-Embedding over the page text (falls back to the card when a page has no text)."""
        import numpy as np
        import torch

        self.lib.pages = pages
        dense_texts = [p.text if p.text.strip() else p.card for p in pages]
        torch.cuda.empty_cache()
        vecs = [self._embed(dense_texts[i:i + EMBED_BATCH], query=False) for i in range(0, len(pages), EMBED_BATCH)]
        self.lib.vecs = np.concatenate(vecs) if vecs else None
        self.lib.bm25 = BM25({p.page_id: p.search_text for p in pages})

    @staticmethod
    def _ocr(images: list) -> list[str]:
        """Classic OCR (RapidOCR, CPU) of photos: used only to help search; Patram still reads the page."""
        try:
            import numpy as np
            from rapidocr_onnxruntime import RapidOCR
        except ImportError:
            return [""] * len(images)
        engine = RapidOCR()
        out = []
        for im in images:
            result, _ = engine(np.asarray(im))
            out.append(" ".join(t for _, t, _ in (result or [])))
        return out

    def add_images(self, images: list, name: str = "upload", cards: dict[int, str] | None = None,
                   texts: list[str] | None = None) -> list[Page]:
        """Phone photos or rendered pages. Patram reads each page into a card unless cards are given."""
        if texts is None:
            self.source_pdf = None
        texts = texts if texts is not None else self._ocr(images)
        pages = []
        for i, im in enumerate(images, 1):
            card = (cards or {}).get(i) or self.read_card(im)
            pages.append(Page(f"{name}#p{i}", im, text=texts[i - 1], card=card))
        self.index(pages)
        return pages

    def add_pdf(self, path: str, max_pages: int = 80) -> list[Page]:
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(path)
        images, layers = [], []
        for i in range(min(len(pdf), max_pages)):
            page = pdf[i]
            w, h = page.get_size()
            images.append(page.render(scale=min(150 / 72, 1600 / max(w, h))).to_pil().convert("RGB"))
            tp = page.get_textpage()
            layers.append(tp.get_text_bounded())
            tp.close()
        name = Path(path).stem
        self.source_pdf = path
        if sum(len(t.strip()) < 50 for t in layers) > len(layers) / 2:   # a scanned PDF: no usable text layer
            layers = None
        return self.add_images(images, name, texts=layers)

    # ------------------------------------------------------------------ answering
    def search(self, question_en: str, question_raw: str, k: int = 3) -> list[Page]:
        import numpy as np

        from kaha.search import tokenize

        bm = self.lib.bm25.rank(question_en)[:50] if tokenize(question_en) else []
        q = self._embed([question_raw], query=True)[0]
        order = [self.lib.pages[j].page_id for j in np.argsort(-(self.lib.vecs @ q))[:50]]
        by_id = {p.page_id: p for p in self.lib.pages}
        return [by_id[i] for i in rrf([r for r in (bm, order) if r])[:k]]

    def ask(self, question: str, answer_language: str | None = None, k: int = 3) -> dict:
        t0 = time.time()
        hindi = bool(DEVANAGARI.search(question))
        q_en = self.to_en.translate([question])[0] if (hindi and self.to_en) else question
        top = self.search(q_en, question, k)
        what = "an insurance policy or another official document"
        reply = self._generate(ANSWER_PROMPT.format(n=len(top), what=what, question=q_en), [p.image for p in top], 200)
        parsed = _parse(reply)
        ans = str(parsed.get("answer", "")).strip()
        found = bool(ans) and ans.upper() != "NOT_FOUND"
        n = parsed.get("image")
        cited = top[int(n) - 1] if found and str(n).isdigit() and 1 <= int(n) <= len(top) else (top[0] if found else None)
        lang = answer_language or ("hi" if hindi else "en")
        shown = ans if found else "This is not written in the pages I found. Ask the insurer in writing."
        if lang == "hi" and self.to_hi:
            shown = self.to_hi.translate_keep_numbers(shown)
        trust = {"verified": False}
        if found and cited:
            from kaha.trust import verify

            trust = verify(ans, str(parsed.get("quote", "") or ""), f"{cited.text}\n{cited.card}",
                           digital=bool(self.source_pdf and cited.text.strip()))
        return {"question": question, "question_en": q_en, "found": found, "answer": shown, "answer_en": ans,
                "quote": parsed.get("quote", ""), "cited_page": cited.page_id if cited else None,
                "cited_image": cited.image if cited else None, "searched_pages": [p.page_id for p in top],
                "verified": trust["verified"], "seconds": round(time.time() - t0, 1), "raw": reply}


def _parse(reply: str) -> dict:
    text = re.sub(r"^```(json)?|```$", "", reply.strip(), flags=re.M).strip()
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return {"answer": text}


class Translator:
    """IndicTrans2 with IndicTransToolkit pre/post-processing. Numbers and rupee amounts are masked first."""

    def __init__(self, path, kw, src_lang, tgt_lang, device):
        import torch
        from IndicTransToolkit.processor import IndicProcessor
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True, **kw)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(path, trust_remote_code=True, dtype=torch.float16,
                                                           **kw).to(device).eval()
        self.ip, self.src, self.tgt, self.device = IndicProcessor(inference=True), src_lang, tgt_lang, device

    def translate(self, texts: list[str]) -> list[str]:
        import torch

        batch = self.ip.preprocess_batch(texts, src_lang=self.src, tgt_lang=self.tgt)
        enc = self.tok(batch, truncation=True, padding="longest", return_tensors="pt").to(self.device)
        with torch.inference_mode():
            gen = self.model.generate(**enc, use_cache=False, min_length=0, max_length=256, num_beams=5)
        dec = self.tok.batch_decode(gen, skip_special_tokens=True, clean_up_tokenization_spaces=True)
        return self.ip.postprocess_batch(dec, lang=self.tgt)

    def translate_keep_numbers(self, text: str) -> str:
        """Translate, but put every number and amount back exactly as written."""
        saved: list[str] = []

        def keep(m):
            saved.append(m.group(0))
            return f"<{len(saved) - 1}>"

        out = self.translate([NUM_MASK.sub(keep, text)])[0]
        for i, n in enumerate(saved):
            out = out.replace(f"<{i}>", n)
        if any(n not in out for n in saved):      # a number got lost: show the English next to the Hindi
            out = f"{out}\n({text})"
        return out
