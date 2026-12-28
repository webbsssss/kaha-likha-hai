# Kaha Likha Hai? · कहाँ लिखा है?

**Ask your health insurance policy a question in Hindi or English. Get the answer with the page it is written on, or a plain "not written here".**

Track 2 (Read, then retrieve) of the Patram Innovision Hackathon by BharatGen. Pages are read by [BharatGen Patram 1.5](https://huggingface.co/bharatgenai/Patram1.5-7B). Hindi questions are matched with [Param2-Embedding-1.4B](https://huggingface.co/bharatgenai/Param2-Embedding-1.4B) and translated with [IndicTrans2](https://huggingface.co/ai4bharat/indictrans2-indic-en-dist-200M).


<!-- GLANCE -->
**At a glance** (281 pages of 7 real policies, 77 questions in Hindi and English, phone photos simulated):
- On phone photos, classic OCR keeps 70% of a page's numbers; **Patram 1.5 keeps 96%**.
- Patram reading the photo answers **82%** correctly vs 68% when it reads OCR text
  (same 3 pages: +13.6 points [+3.0, +25.8]), with fewer silent errors (8% vs 18%).
- Hindi questions (translated with IndicTrans2) are answered correctly 76% of the time vs 82% in English (-6.1 points [-15.2, +3.0]); on the public MMLongBench-Doc
  benchmark, image reading beats the text layer 36% vs 23% (+13.6 points [+4.5, +25.0]).
- Free to run: 19 s per page on Kaggle's 2× T4, $3.78 per 1,000 pages at cloud rates.
- **Browse every answer with its boxed page:** [results explorer](https://huggingface.co/spaces/beingwebs/kaha-likha-hai-results)
- Video (2:57, narrated by Anumit Bajpai): [docs/video.mp4](docs/video.mp4) · Write-up: [docs/writeup.pdf](docs/writeup.pdf) · Try your own policy:
  [notebooks/try_your_policy.ipynb](notebooks/try_your_policy.ipynb)
<!-- /GLANCE -->

## The problem

- In FY25, **29.5 lakh health insurance claims were rejected** (8.39% of 3.51 crore claims, about 8,500 a day). Waiting periods and non-disclosure top the reasons ([Moneycontrol, citing IRDAI data](https://www.moneycontrol.com/news/business/personal-finance/around-8-500-health-insurance-claims-rejected-every-day-waiting-periods-non-disclosure-top-the-reasons-14108500.html)).
- The policy wording that decides a claim runs 25 to 85 pages of English, with limits buried in tables. About 10.6% of Indians speak English (Census 2011).
- Many policyholders have only a printed policy kit, so the realistic input is a **phone photo**. Photos have no text layer, and classic OCR loses words and numbers on them (measured below).

**User:** Sunita's father needs cataract surgery. She photographs his policy and asks in Hindi *"मोतियाबिंद के ऑपरेशन के लिए कितना कवर मिलता है?"* She gets: *25% of the sum insured or ₹40,000, whichever is lower, per eye* with page 8 shown, and the 24-month waiting period on page 10. If she asks about something the policy does not say, she is told so, instead of getting a guess.

## How it works

```
policy PDF or phone photos
  └─ Patram 1.5 reads each page image into a "card" (OCR 3.0 prompt: topics with clause numbers, every limit/amount/period
     copied with its label, and what was unclear)
question (Hindi or English)
  ├─ IndicTrans2: Hindi → English (for keyword search and for Patram)
  ├─ Param2-Embedding: the Hindi question itself, matched by meaning
  └─ fused search = BM25 over (Patram card + page text), Param2 over the page text, reciprocal rank fusion
     → top 3 pages (page text = PDF text layer, or classic OCR of a photo: it only helps search)
Patram 1.5 reads those 3 page images and the question
  └─ JSON: {answer, image number, exact quote}  or  {"answer": "NOT_FOUND"}
answer translated back to Hindi with every number kept exactly as printed, shown next to the page image
```

Code: `kaha/pipeline.py` (live system), `app.py` (demo), `scripts/` (evaluation), `evaluate.py` (one command for all results).

## Evaluation

Three questions, each answered with numbers and 95% bootstrap intervals over questions.

| | Question | Compared |
|---|---|---|
| RQ1 | Which reading of a page makes the best search index, on clean PDFs and on phone photos? | PDF text layer · RapidOCR (PP-OCR, CPU) · Patram card |
| RQ2 | Can Hindi questions find English pages? | English · Hindi as is (Param2) · Hindi translated (IndicTrans2) × BM25 / Param2 / hybrid |
| RQ3 | Does reading the page image beat reading OCR text, and does it say "not found" when it should? | Patram on page images (P1) · Patram on RapidOCR text (P2) · Patram on the PDF text layer (P3) |

**Data**
- *Our set (insurance):* 7 public documents from 5 insurers (HDFC ERGO Arogya Sanjeevani and my:Optima Secure with its Customer Information Sheet, Star Family Health Optima, Niva Bupa ReAssure 2.0, Care Supreme, Tata AIG MediCare): **281 pages**. Each page also gets a simulated phone photo (tilt, uneven light, soft focus, noise, WhatsApp-style JPEG; `kaha/degrade.py`, seeded). **77 questions in English and Hindi**, 66 answerable and 11 not answerable from the document. Gold pages are defined by evidence patterns matched against the PDF text layer (`scripts/build_questions.py`), so every label can be audited. Questions, Hindi wording and expected answers come from the policy text and were **reviewed question by question by Anumit Bajpai, a native Hindi speaker** (`docs/question_review_reviewed.csv`). He passed 62 of 77 and flagged 15. For 8 of the flagged ones the review sheet had cut the clause short (the sheet now shows the whole clause); for the other 7 the expected answer was made more precise, and two gained a missing evidence page (OS08 gloves list, CS07 waiting-period heading). 8 wording notes on passed questions were also applied. No scoring key changed, so no model was re-run. He also rewrote 39 Hindi questions the way people actually ask (`question_hi_native`); the evaluation used the original wording.
- *Public benchmark:* [MMLongBench-Doc](https://github.com/mayubo2333/MMLongBench-Doc) (CC BY-NC 4.0, research use), the 6 "Administration/Industry file" documents: 96 pages, 59 questions, 15 unanswerable, 17 needing more than one page. Search runs on the PDF text layer here; Patram reads the retrieved page images.

**Answer scoring** is rule-based so anyone can re-run it (`scripts/score_answers.py`): an answer is correct when every expected number or polarity in the question's `answer_keys` appears; for MMLongBench-Doc, integer match, list containment or token F1 ≥ 0.6. We also report page-citation accuracy, false "not found", correct "not found" on unanswerable questions, and **silent errors** (a wrong answer with no flag).

### Results

<!-- RESULTS -->
All numbers below are printed by `python evaluate.py` from the files in `results/` (95% bootstrap intervals in the
output). 66 answerable + 11 unanswerable questions; 281 pages; phone photos simulated.

**Reading (reference = PDF text layer).**

| | Clean render | Phone photo |
|---|---|---|
| RapidOCR word error rate (281 pages) | 33% | 66% |
| Numbers on the page kept, RapidOCR → Patram 1.5 Markdown (62-page sample) | 93% → 98% | 70% → 96% |

**RQ1 + RQ2: finding the right page (recall@3, "my policy" mode).**

| Index | Clean PDF | Phone photo |
|---|---|---|
| BM25 on PDF text layer / RapidOCR text | 95% | 73% |
| BM25 on Patram card alone | – | 73% |
| **Fused: BM25 on card + page text, Param2 on page text (ours)**, English question | 94% | 88% |
| Fused, Hindi question as typed (Param2 does the cross-language match) | – | 71% |
| Fused, Hindi question translated with IndicTrans2 | – | 82% |

Finding: the card alone is a weak index (it keeps the facts but drops the page's wording); card **plus** page text is the best
index we tested, and on photos it beats OCR text alone.

**RQ3: Patram reading the page image vs Patram reading text** (photos: same 3 pages).

| | Clean PDF | Phone photo |
|---|---|---|
| Correct, Patram reads the page images | 80% | 82% |
| Correct, Patram reads the text (text layer / RapidOCR) | 82% | 68% |
| Correct "not written here" on unanswerable (image) | 91% | 91% |
| Silent errors, image vs OCR text | – | 8% vs 18% |
| Correct with Hindi questions (translated), image | – | 76% |

Intervals: photo image 81.8% [71.2, 90.9], photo OCR text 68.2% [57.6, 78.8],
clean image 80.3% [71.2, 89.4], clean text layer 81.8% [72.7, 90.9].

**Real phone photos.** A teammate printed the Arogya Sanjeevani policy and photographed 22 pages with his phone (`data/real_photos/`, matched to pages automatically by `scripts/real_photos_prepare.py`). RapidOCR on these photos: word error 27% (our simulated photos of the same pages: 77%; clean renders: 29%). Numbers in the body text kept: 80% (simulated 87%; clean 90%); counting all numbers, 57% vs 71% vs 93%, because the real photos lose the tiny footer print and one table page photographed sideways. So our simulated photos are much harsher on words but slightly kinder on numbers than real ones. Finding the page (fused search, right page in the top 3, the 13 answerable questions whose pages were photographed): real photos 12/13, our simulated photos of the same pages 11/13, clean PDF 13/13; with the Hindi question translated: 10/13, 11/13 and 11/13.

**Public benchmark, MMLongBench-Doc** (6 administration/industry documents, 96 pages, 59 questions; search on the text layer):
Patram on page images 36% correct vs Patram on the text layer 23%; correct "not found"
60% vs 67%. Scored with our rule-based checker, not the official GPT-4o protocol.

**Trust check** (`kaha/trust.py`; the app shows it as a badge). Is the answer really on the cited page? On digital PDFs the
quote and every number must be on the page: it verifies 85% of answerable questions, 93%
of verified answers are correct, and silent errors go 9% → 5%. On photos only the numbers can be checked
(OCR garbles whole lines): 88% verified, 91% correct among them, silent errors
8% → 8%. So the check helps on PDFs; on photos it confirms the numbers but cannot catch more errors.

**Is the scorer right?** We re-read 40 randomly sampled scored answers against the policy text
(`scripts/audit_scorer.py`, `docs/scorer_audit.csv`): the automatic verdict agreed on 40/40, after fixing one rule the
audit exposed (an over-long list was counted as correct on MMLongBench-Doc). Reading the answer text alone, without the quote
shown next to it, photo answers are 74% (image) vs 61% (OCR text): the gap holds.

**Speed and cost (Kaggle 2× T4, fp16):** 19 s per page for a card (186 output tokens),
44 s for full Markdown (668 tokens); $3.78 per 1,000 pages at a $0.70/h rate for
two T4s; a 50-page policy is indexed once in about 16 minutes.

**Failures (main pipeline, photos):** 45 ok: correct, 9 ok: correct (cited another page), 4 search miss, 5 false not found, 10 ok: said not found, 3 wrong reading, 1 answered an unanswerable question.
Examples with pages: `python scripts/failures.py`.

<!-- /RESULTS -->


**Tested as a judge would:** Anumit ran `notebooks/try_your_policy.ipynb` on a fresh Kaggle account (GPU T4 x2). It read all 29 pages of the public Arogya Sanjeevani PDF, answered the Hindi cataract question in Hindi with page 8 and the quote (✓ verified), said "not written" for the premium, and answered a new question of his own (road ambulance: Rs 2,000, page 7). For the pre-existing-disease question it answered "36 months" but cited page 10, while the quoted clause is on page 9; the trust check caught this and showed ⚠ "check the page" instead of ✓. Screenshots and a transcript: `docs/judge_test/`. His first run stopped on a missing package (`rapidfuzz`); that was fixed in the notebook the same day.

## Reproduce

**All tables, no GPU (about 6 minutes on a laptop CPU, most of it rendering the 281 pages; tested with Python 3.13):**
```bash
pip install -r requirements.txt
python scripts/fetch_corpus.py          # downloads the 7 public policy PDFs from the insurers (checks sha256)
python scripts/prepare_pages.py         # renders pages and the simulated phone photos
python evaluate.py                      # prints every number in this README from results/
pytest -q
```

**GPU steps (free, on Kaggle 2× T4):** accept the licences of Patram 1.5, Param2-Embedding-1.4B and IndicTrans2 on Hugging Face, run `hf auth login` and `kaggle auth login`, then:
```bash
python scripts/read_ocr.py --condition clean && python scripts/read_ocr.py --condition photo   # baseline, CPU
python scripts/kaggle_launch.py --spec data/specs/cards.json --name kaha-read-cards --hours 4
python scripts/kaggle_launch.py --spec data/specs/markdown.json --name kaha-read-markdown --hours 3
# answers (each job also translates the Hindi questions, embeds pages and queries with Param2, and ranks pages)
python scripts/kaggle_answer_launch.py --name kaha-answer-txt --cards-kernel "" --job-regex "\|mmlb\|"
python scripts/kaggle_answer_launch.py --name kaha-answer-base --pipelines P2,P3 --skip-data
python scripts/kaggle_answer_launch.py --name kaha-answer-img --pipelines P1 --conditions clean,photo --fill-cards clean,photo --skip-data
python scripts/kaggle_answer_launch.py --name kaha-answer-fused --pipelines P1,P2 --job-regex "\|F[12]\|" --skip-data
python scripts/kaggle_pipeline_test.py   # end-to-end test of kaha/pipeline.py (what app.py --live and ask.py run)
python scripts/kaggle_fetch.py <name>    # downloads each run's output into results/kaggle/<name>/
```
The notebooks are private. Your Hugging Face token never leaves your machine: the launcher sends 1-hour download links, and the notebook checks every weight file's sha256. Model revisions are pinned (`MODEL_REVISION` in `scripts/gpu_read.py`). On a single GPU with 20 GB or more, `scripts/gpu_read.py` and `scripts/gpu_answer.py` run directly (bf16).

**Try it on your own policy:** open `notebooks/try_your_policy.ipynb` on Kaggle (free GPU T4 x2), or `python ask.py --pdf your.pdf -q "..."` / `python app.py --live --share` on a GPU machine. Without a GPU, `python app.py` searches the sample policies using Patram's saved page readings.

## Data, licences and safety
- Policy wordings are public documents published by the insurers. They are not stored in this repository; `data/corpus.json` lists their URLs and checksums.
- No personal data: no real policy schedules, Aadhaar, PAN, bank or medical records.
- MMLongBench-Doc is CC BY-NC 4.0 and used for evaluation only. No benchmark data was used to tune prompts or train anything.
- Code: Apache 2.0. Patram 1.5, Param2-Embedding (Apache 2.0) and IndicTrans2 (MIT) are used unmodified.
- Answers help people understand their policy. They are not a claim decision.

## Limits
- Patram's model card lists English and code-mixed pages; Hindi support here is on the question side (policies in English).
- The main photo results use simulated photos of all 281 pages. Real photos were taken of one policy only (22 of its 29 pages; see "Real phone photos" above): that is a check, not a full test set.
- 77 questions over 7 documents is small; intervals are wide and reported.
- Gold labels come from the PDF text layer: reviewed by a native Hindi speaker on the team, and auditable through evidence patterns.
