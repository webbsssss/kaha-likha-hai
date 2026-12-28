"""Kaha Likha Hai? (Where is it written?) Ask your health insurance policy a question in Hindi or English.

    python app.py --live            # GPU: Patram 1.5 reads your PDF or phone photos and answers, citing the page
    python app.py                   # CPU: search the 7 sample policies with Patram's saved page readings

The CPU mode is what runs on the free Hugging Face Space. It uses Patram's page cards and answers recorded on a
GPU (results/), searches them with BM25 (and Param2-Embedding when its vectors are present), and shows the page.
It never invents an answer: for a new question it shows the pages and what Patram read on them.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from functools import lru_cache
from pathlib import Path

import gradio as gr

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from kaha.search import BM25, load_texts  # noqa: E402

DEVANAGARI = re.compile(r"[\u0900-\u097F]")
CSS = ".answer {font-size: 1.15rem} .found {border-left: 6px solid #1a7f37; padding-left: 10px} " \
      ".notfound {border-left: 6px solid #bf8700; padding-left: 10px}"
EXAMPLES = [
    ["मोतियाबिंद (cataract) के ऑपरेशन के लिए कितना कवर मिलता है?", "HDFC ERGO Arogya Sanjeevani"],
    ["5 लाख की बीमा राशि पर कौन सा कमरा मिलेगा?", "Star Health Family Health Optima"],
    ["Is there any limit on the room I can choose?", "Niva Bupa ReAssure 2.0"],
    ["What is the yearly premium for a 40-year-old with Rs 5 lakh cover?", "HDFC ERGO Arogya Sanjeevani"],
]


# ------------------------------------------------------------------------------------------- offline (CPU) mode
@lru_cache(maxsize=1)
def offline_data():
    manifest = json.loads((ROOT / "data" / "corpus.json").read_text(encoding="utf-8"))
    products = {}
    for d in manifest["documents"]:
        products.setdefault(f"{d['insurer'].split(' General')[0].split(' Health')[0]} {d['product']}".strip(), [])
    names = {"hdfc_arogya_sanjeevani_pw": "HDFC ERGO Arogya Sanjeevani",
             "hdfc_optima_secure_pw": "HDFC ERGO my:Optima Secure", "hdfc_optima_secure_cis": "HDFC ERGO my:Optima Secure",
             "star_family_health_optima_pw": "Star Health Family Health Optima",
             "niva_reassure2_pw": "Niva Bupa ReAssure 2.0", "care_supreme_pw": "Care Supreme",
             "tata_medicare_pw": "Tata AIG MediCare"}
    cards = load_texts("patram_card", "clean")
    layer = load_texts("text_layer", "clean")
    qs = [json.loads(line) for line in open(ROOT / "data" / "questions" / "questions.jsonl", encoding="utf-8")]
    recorded = {}
    for f in sorted((ROOT / "results").glob("**/answers.jsonl")):
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            qid, pipe, cond, lang = r["job"].split("|")
            if pipe == "P1" and cond == "clean" and lang == "en":
                recorded[qid] = r
    return names, cards, layer, qs, recorded


def page_image(page_id: str, condition: str = "clean"):
    doc, p = page_id.split("#p")
    f = ROOT / "data" / "pages" / condition / doc / f"p{int(p):03d}.{'png' if condition == 'clean' else 'jpg'}"
    if f.exists():
        return str(f)
    try:  # render on demand from the PDF (the Space downloads PDFs at start-up)
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(str(ROOT / "data" / "pdfs" / f"{doc}.pdf"))
        page = pdf[int(p) - 1]
        w, h = page.get_size()
        img = page.render(scale=min(150 / 72, 1600 / max(w, h))).to_pil()
        f.parent.mkdir(parents=True, exist_ok=True)
        img.save(f)
        return str(f)
    except Exception:
        return None


@lru_cache(maxsize=1)
def _trust() -> dict:
    f = ROOT / "results" / "trust_check.json"
    return {d["job"]: d["status"] for d in json.loads(f.read_text(encoding="utf-8"))["detail"]} if f.exists() else {}


def trust_status(job: str) -> str:
    return _trust().get(job, "")


def boxed(page_id: str, quote: str):
    """The page with Patram's quoted words boxed (digital PDFs); the plain page if the quote is not found."""
    doc, p = page_id.split("#p")
    pdf = ROOT / "data" / "pdfs" / f"{doc}.pdf"
    if quote and pdf.exists():
        from kaha.highlight import highlight
        img, found = highlight(pdf, int(p), quote)
        if found:
            return img
    return page_image(page_id)


def facts_of(card: str) -> str:
    m = re.search(r"FACTS:(.*?)(UNCLEAR:|$)", card, re.S)
    body = (m.group(1) if m else card).strip()
    items = [x.strip(" -;") for x in re.split(r";\s|\n", body) if x.strip(" -;")]
    return "\n".join(f"- {x}" for x in items[:12]) or "- (no figures on this page)"


def offline_ask(question: str, product: str):
    names, cards, layer, qs, recorded = offline_data()
    if not question.strip():
        return "Type a question.", None, ""
    docs = {d for d, n in names.items() if n == product}
    pool = {pid: t for pid, t in cards.items() if pid.split("#")[0] in docs}
    if not pool:
        return "Patram's page readings for this policy are not loaded yet.", None, ""
    # Same question as one we evaluated? Then show Patram's recorded answer for it.
    norm = question.strip().lower()
    match = next((q for q in qs if q["product"] == product and norm in (q["question_en"].lower(), q["question_hi"])),
                 None)
    bm = BM25({pid: t + "\n" + layer.get(pid, "") for pid, t in pool.items()})
    ranking = bm.rank(question if not DEVANAGARI.search(question) else (match["question_en"] if match else question))
    top = ranking[:3]
    if match and match["qid"] in recorded:
        r = recorded[match["qid"]]
        reply = r["reply"]
        m = re.search(r'"answer"\s*:\s*"([^"]*)"', reply)
        ans = m.group(1) if m else reply
        img_n = re.search(r'"image"\s*:\s*(\d+)', reply)
        cited = r["top_pages"][int(img_n.group(1)) - 1] if img_n and int(img_n.group(1)) <= len(r["top_pages"]) else r["top_pages"][0]
        if ans.strip().upper() == "NOT_FOUND":
            html = ("<div class='notfound answer'><b>Not written in this policy.</b> Patram read the closest pages "
                    f"({', '.join(p.split('#p')[1] for p in r['top_pages'])}) and did not find it. "
                    "Ask the insurer in writing.</div>")
            return html, page_image(r["top_pages"][0]), "Recorded Patram 1.5 answer (GPU run)"
        q_m = re.search(r'"quote"\s*:\s*"([^"]*)"', reply)
        quote = q_m.group(1) if q_m else ""
        status = trust_status(f"{match['qid']}|P1|clean|en")
        badge = ("<br><span style='color:#1a7f37'>✓ quote and numbers found on the page</span>" if status == "verified"
                 else "<br><span style='color:#9a6700'>⚠ check the page: the quote or a number could not be matched</span>"
                 if status == "check the page" else "")
        html = (f"<div class='found answer'><b>{ans}</b><br>Written on page {cited.split('#p')[1]} of "
                f"{cited.split('#')[0]}: <i>\u201c{quote}\u201d</i>{badge}</div>")
        return html, boxed(cited, quote), "Recorded Patram 1.5 answer (GPU run); the box shows the quoted words"
    best = top[0]
    html = (f"<div class='notfound answer'>This free page has no GPU, so Patram cannot answer new questions here. "
            f"The most relevant page is <b>page {best.split('#p')[1]}</b> of {best.split('#')[0]}; "
            f"this is what Patram read on it:<br><pre>{facts_of(pool[best])}</pre>"
            f"Other pages to check: {', '.join('p' + p.split('#p')[1] for p in top[1:])}.</div>")
    return html, page_image(best), "Search over Patram's saved page readings (BM25)"


# ------------------------------------------------------------------------------------------- live (GPU) mode
PIPE = None


def live_load_policy(pdf, photos, sample):
    global PIPE
    from PIL import Image

    if PIPE is None:
        from kaha.pipeline import Pipeline
        PIPE = Pipeline.load()
    if pdf is not None:
        pages = PIPE.add_pdf(pdf if isinstance(pdf, str) else pdf.name)
    elif photos:
        pages = PIPE.add_images([Image.open(p if isinstance(p, str) else p.name).convert("RGB") for p in photos], "photos")
    elif sample:
        pages = PIPE.add_pdf(str(ROOT / "data" / "pdfs" / f"{sample}.pdf"))
    else:
        return "Upload a PDF, or photos of the pages, or pick a sample policy."
    unclear = sum(1 for p in pages if re.search(r"UNCLEAR:\s*(?!none)", p.card or "", re.I))
    return f"Patram read {len(pages)} pages." + (f" {unclear} page(s) have parts it could not read clearly; "
                                                  "retake those photos for best results." if unclear else "")


def live_ask(question):
    if PIPE is None or not PIPE.lib.pages:
        return "Load a policy first.", None, ""
    r = PIPE.ask(question)
    if r["found"]:
        badge = ("<span style='color:#1a7f37'>✓ quote and numbers found on the page</span>" if r.get("verified")
                 else "<span style='color:#9a6700'>⚠ check the page: the quote or a number could not be matched</span>")
        html = (f"<div class='found answer'><b>{r['answer']}</b><br>Written on page "
                f"{r['cited_page'].split('#p')[1]}: <i>\u201c{r['quote']}\u201d</i><br>{badge}</div>")
    else:
        html = f"<div class='notfound answer'><b>{r['answer']}</b></div>"
    image = r["cited_image"]
    if r["found"] and PIPE.source_pdf:
        from kaha.highlight import highlight
        image, _ = highlight(PIPE.source_pdf, int(r["cited_page"].split("#p")[1]), r["quote"])
    return html, image, f"Searched pages {', '.join(p.split('#p')[1] for p in r['searched_pages'])} " \
                                   f"in {r['seconds']} s"


# ------------------------------------------------------------------------------------------- UI
def build(live: bool):
    names, *_ = offline_data()
    products = sorted(set(names.values()))
    with gr.Blocks(title="Kaha Likha Hai?") as demo:
        gr.Markdown("# Kaha Likha Hai? \u00b7 \u0915\u0939\u093e\u0901 \u0932\u093f\u0916\u093e \u0939\u0948?\n"
                    "Ask your health insurance policy a question in Hindi or English. The answer comes with the page "
                    "it is written on, or a plain *not written here*. Pages are read by **BharatGen Patram 1.5**.")
        if live:
            with gr.Row():
                pdf = gr.File(label="Policy PDF", file_types=[".pdf"])
                photos = gr.File(label="or photos of the pages", file_count="multiple", file_types=["image"])
                sample = gr.Dropdown(choices=sorted(n for n in names), label="or a sample policy")
            status = gr.Markdown()
            gr.Button("Read the policy").click(live_load_policy, [pdf, photos, sample], status)
            q = gr.Textbox(label="Your question (Hindi or English)")
            ask_btn = gr.Button("Ask", variant="primary")
            out, img, info = gr.HTML(), gr.Image(label="The page it is written on", height=640), gr.Markdown()
            ask_btn.click(live_ask, q, [out, img, info])
            q.submit(live_ask, q, [out, img, info])
        else:
            with gr.Row():
                q = gr.Textbox(label="Your question (Hindi or English)", scale=3)
                prod = gr.Dropdown(choices=products, value=products[0], label="Policy", scale=2)
            ask_btn = gr.Button("Ask", variant="primary")
            out, img, info = gr.HTML(), gr.Image(label="The page it is written on", height=640), gr.Markdown()
            ask_btn.click(offline_ask, [q, prod], [out, img, info])
            q.submit(offline_ask, [q, prod], [out, img, info])
            gr.Examples(EXAMPLES, [q, prod])
        gr.Markdown("Answers are for understanding your policy, not a claim decision. Sample policies are public "
                    "documents from their insurers. Code and evaluation: see the repository README.")
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()
    if not (ROOT / "data" / "pdfs").exists() or not any((ROOT / "data" / "pdfs").glob("*.pdf")):
        import subprocess
        import threading

        # The public policy PDFs are fetched from the insurers' own URLs (checked against sha256), not stored here.
        threading.Thread(target=lambda: subprocess.run([sys.executable, str(ROOT / "scripts" / "fetch_corpus.py")]),
                         daemon=True).start()
    build(a.live).launch(share=a.share, css=CSS)
