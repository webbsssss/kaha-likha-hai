"""Build notebooks/try_your_policy.ipynb: run Kaha Likha Hai? on your own PDF on a free Kaggle GPU.

    python scripts/make_notebook.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/webbsssss/kaha-likha-hai"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip().splitlines(keepends=True)}


CELLS = [
    md(f"""
# Kaha Likha Hai? · Try it on your own policy

Ask a health insurance policy (or any English document) a question in Hindi or English. The answer comes with the
page it is written on, or "not written here". Pages are read by **BharatGen Patram 1.5**.

**Setup (2 minutes):**
1. *Settings → Accelerator → GPU T4 x2*, and *Internet on* (needs a phone-verified Kaggle account).
2. Accept the model licences (instant): [Patram 1.5](https://huggingface.co/bharatgenai/Patram1.5-7B),
   [Param2-Embedding](https://huggingface.co/bharatgenai/Param2-Embedding-1.4B),
   [IndicTrans2 indic-en](https://huggingface.co/ai4bharat/indictrans2-indic-en-dist-200M),
   [IndicTrans2 en-indic](https://huggingface.co/ai4bharat/indictrans2-en-indic-dist-200M).
3. *Add-ons → Secrets*: add `HF_TOKEN` with a Hugging Face read token, and switch it on for this notebook.

Then *Run all*. Code and evaluation: {REPO}
"""),
    code(f"""
!git clone -q {REPO} /kaggle/working/kaha
%cd /kaggle/working/kaha
!pip install -q "torch==2.10.0" torchvision "transformers==4.57.6" accelerate einops sentencepiece sacremoses IndicTransToolkit pypdfium2 rapidocr-onnxruntime rapidfuzz
!pip install -q "transformers==4.57.6"
"""),
    code("""
import os
from kaggle_secrets import UserSecretsClient
os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
import sys; sys.path.insert(0, "/kaggle/working/kaha")
from kaha.pipeline import Pipeline
pipe = Pipeline.load()          # Patram 1.5 (fp16 over the two T4s), Param2-Embedding, IndicTrans2; about 4 minutes
"""),
    md("""
## Your document
Put a PDF URL below, or upload a PDF / photos with *Add Input* and point `PDF_PATH` / `PHOTOS` at them.
Patram reads every page once (about 15 to 45 s per page on 2x T4), then each question takes about 10 to 20 s.
"""),
    code("""
PDF_URL = "https://www.hdfcergo.com/docs/default-source/downloads/policy-wordings/health/arogya-sanjeevani-policy-retail-pw.pdf"
PDF_PATH = None      # e.g. "/kaggle/input/my-policy/policy.pdf"
PHOTOS = []          # e.g. sorted(glob.glob("/kaggle/input/my-photos/*.jpg"))

import requests, tempfile
from PIL import Image
if PHOTOS:
    pages = pipe.add_images([Image.open(p).convert("RGB") for p in PHOTOS], "photos")
else:
    path = PDF_PATH
    if path is None:
        path = tempfile.mktemp(suffix=".pdf")
        open(path, "wb").write(requests.get(PDF_URL, timeout=120, headers={"User-Agent": "Mozilla/5.0"}).content)
    pages = pipe.add_pdf(path, max_pages=40)
print(f"Patram read {len(pages)} pages")
print(pages[7].card[:800] if len(pages) > 7 else pages[0].card[:800])
"""),
    code("""
from IPython.display import display
def ask(q):
    r = pipe.ask(q)
    print("Q:", q)
    print("A:", r["answer"])
    if r["found"]:
        print("   page", r["cited_page"].split("#p")[1], "|", r["quote"])
        print("   ✓ quote and numbers found on the page" if r.get("verified") else "   ⚠ check the page")
        img = r["cited_image"]
        if r.get("verified") and getattr(pipe, "source_pdf", None):
            try:   # box the quoted words on the PDF page
                from kaha.highlight import highlight
                img, _ = highlight(pipe.source_pdf, int(r["cited_page"].split("#p")[1]), r["quote"])
            except Exception as e:
                print("   (could not box the quote:", e, ")")
        display(img.resize((img.width // 2, img.height // 2)))
    else:
        print("   searched pages", [p.split("#p")[1] for p in r["searched_pages"]])
    print(f"   ({r['seconds']} s)")

ask("मोतियाबिंद (cataract) के ऑपरेशन के लिए कितना कवर मिलता है?")
ask("What is the waiting period for pre-existing diseases?")
ask("What is the yearly premium for a 40-year-old with Rs 5 lakh cover?")   # not in the policy: expect "not written"
"""),
    code("""
ask("Your own question here")
"""),
]


def main() -> None:
    nb = {"cells": CELLS, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                      "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    dst = ROOT / "notebooks" / "try_your_policy.ipynb"
    dst.parent.mkdir(exist_ok=True)
    dst.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", dst.relative_to(ROOT))


if __name__ == "__main__":
    main()
