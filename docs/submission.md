# HackerEarth submission: copy-paste text

**Track:** Track 2 · Read, then retrieve

**Project name:** Kaha Likha Hai? (कहाँ लिखा है? · "Where is it written?")

**One line:** Ask your health insurance policy a question in Hindi or English, from a PDF or a phone photo, and get the answer with the page and the exact words it is written in, or a plain "not written here".

**Team:** Vaibhav Gupta, Anumit Bajpai

**Links**
- Code (public repository): https://github.com/webbsssss/kaha-likha-hai
- Evaluation, one command, no GPU: `python evaluate.py` (prints every number in the write-up from `results/`)
- Try it on your own PDF on a free GPU: `notebooks/try_your_policy.ipynb` (Kaggle, GPU T4 x2)
- Results explorer (every question, Patram's answer, the boxed page): https://huggingface.co/spaces/beingwebs/kaha-likha-hai-results
- Video (≤ 3 min): docs/video.mp4 · Write-up (2 pages): docs/writeup.pdf

**Short description (for the form)**
India rejected 29.5 lakh health insurance claims in FY25, and waiting periods and exclusions are among the top reasons. Those rules are written in 25 to 85 pages of English, and many families only have the printed copy. Kaha Likha Hai? lets anyone ask in Hindi or English. Patram 1.5 reads every page image (PDF or phone photo) into a card of clauses and limits with an OCR 3.0 prompt. Fused search (BM25 over the card plus page text, and BharatGen Param2-Embedding by meaning) finds the top 3 pages. Patram reads those page images and answers with the page and exact quote, or says NOT_FOUND. The quote is boxed on the page, and the answer goes back to Hindi with every number kept exactly as printed.

We tested it honestly: 281 pages of 7 real public policies, each also as a simulated phone photo; 77 questions in English and Hindi (11 not answerable from the document), drafted from the policy text and then checked one by one by a native Hindi speaker on the team; MMLongBench-Doc as a public benchmark. Baselines are the PDF text layer, RapidOCR, and Patram reading OCR text instead of the image. Scoring is rule-based (no LLM judge, 40/40 agreement in a hand audit) with 95% bootstrap intervals, and the failures are reported by type. Everything runs on open weights on free Kaggle GPUs (2× T4), so insurers and TPAs can run it on their own servers.

**Key results** (`python evaluate.py`): on phone photos, Patram reading the page image answers 81.8% correctly vs 68.2% when it reads OCR text of the same pages (+13.6 points, 95% CI +3.0 to +25.8), with fewer silent errors (7.8% vs 18.2%). Hindi questions: 75.8%. On clean digital PDFs, image and text layer tie (80.3% vs 81.8%). On MMLongBench-Doc, page images beat the text layer (36.4% vs 22.7%). The trust check verifies 85% of answers on PDFs, 93% of them correct. A teammate ran the judge notebook on a fresh Kaggle account: it read the 29-page policy, answered a Hindi question in Hindi with the page, said "not written" for a premium question, and flagged a wrong page citation with ⚠. He also photographed 22 printed pages, which we use as a real-photo check.

**Data and safety:** only public policy documents (fetched from the insurers' URLs, not redistributed) and MMLongBench-Doc (CC BY-NC, evaluation only). No personal data. Answers help people understand their policy; they are not a claim decision.

**Use of Patram 1.5:** page reading (OCR 3.0 card prompt), full-page Markdown (reading-quality test), multi-image question answering with page citation and quote, and abstention (NOT_FOUND).

**Form fields**
- Video URL: https://beingwebs-kaha-likha-hai-results.static.hf.space/video.mp4 (same file as docs/video.mp4, 2:57, narrated by Anumit Bajpai)
- Presentation: docs/slides.pdf (10 slides)
- Demo Link: https://huggingface.co/spaces/beingwebs/kaha-likha-hai-results (every question, Patram's answer, the boxed page)
- Repository URL: https://github.com/webbsssss/kaha-likha-hai
- Source Code: zip of the repository (`git archive`)
- Additional File: write-up, slides, video, the teammate's fresh-account test, the reviewed question sheet

**Instructions to Run**

A. Re-check every number, no GPU (about 6 minutes on a laptop, tested with Python 3.13):
1. `git clone https://github.com/webbsssss/kaha-likha-hai` and `cd kaha-likha-hai`
2. `pip install -r requirements.txt`
3. `python scripts/fetch_corpus.py` (downloads the 7 public policy PDFs from the insurers and checks their sha256)
4. `python scripts/prepare_pages.py` (renders the pages and the simulated phone photos)
5. `python evaluate.py` (prints every number in the README and write-up from the recorded runs in results/)
6. `pytest -q`

B. Try it on your own policy, free Kaggle GPU (about 15 minutes):
1. In Kaggle, create a notebook and use File → Import Notebook with https://github.com/webbsssss/kaha-likha-hai/blob/main/notebooks/try_your_policy.ipynb
2. Settings: Accelerator GPU T4 x2, Internet on (phone-verified account).
3. Accept the model licences on Hugging Face (links in the first cell): Patram 1.5, Param2-Embedding-1.4B, IndicTrans2.
4. Add-ons → Secrets: add HF_TOKEN (a Hugging Face read token) and switch it on for the notebook.
5. In the "Your document" cell set PDF_URL or PDF_PATH (or PHOTOS for phone photos), then Run All. Ask more with ask("...") in Hindi or English. Each answer shows the page, the quote and a ✓ or ⚠ badge.

C. No setup: the results explorer (Demo Link) shows all 77 questions with Patram's answers and the boxed pages.

D. On your own GPU (20 GB+): `python ask.py --pdf policy.pdf --question "..."` or `python app.py --live`.
