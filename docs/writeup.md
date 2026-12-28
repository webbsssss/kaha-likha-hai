# Kahaan Likha Hai? (Where is it written?)
**Ask your health insurance policy a question in Hindi or English; get the answer with the page it is written on, or "not written here".**
Patram Innovision Hackathon · Track 2 (Read, then retrieve) · Team: Vaibhav Gupta, Anumit Bajpai · Code: github.com/webbsssss/kahaan-likha-hai

## 1. Problem
India rejected **29.5 lakh health insurance claims in FY25**, about 8,500 a day, with waiting periods and non-disclosure as top reasons (IRDAI data via Moneycontrol). The clauses that decide a claim sit in 25 to 85 pages of English policy wording, often in tables, and many families hold only a printed copy. About 10.6% of Indians speak English. Our user is a policyholder or the relative helping them (or a hospital TPA desk, a CSC operator, a claims helper) who needs one clause, fast, in their language, and needs to know when the policy simply does not say.

## 2. Approach
1. **Read every page with Patram 1.5 (OCR 3.0 prompt).** The page image becomes a short "card": topics with clause numbers, every limit, amount and period copied with its label, and anything unreadable. It works the same on a digital PDF and on a phone photo, which has no text layer.
2. **Search across languages.** A Hindi question is matched by meaning with Param2-Embedding-1.4B and, in parallel, translated to English with IndicTrans2 for keyword search (BM25). The two rankings are fused (reciprocal rank fusion) into the top 3 pages.
3. **Answer from the page images, or abstain.** Patram reads the 3 page images and replies in JSON with the answer, the image it came from and the exact quote, or `NOT_FOUND`. The answer is translated back to Hindi with every number restored exactly as printed, and shown next to the cited page.

## 3. Evaluation design
- **Our test set:** 7 public policy documents from 5 insurers, 281 pages, each also as a simulated phone photo (tilt, uneven light, blur, noise, JPEG). 77 questions written in English and Hindi, 11 of them not answerable from the document. Gold pages are defined by evidence patterns over the PDF text layer, so every label is auditable (questions written from the policy text, then checked by us).
- **Public benchmark:** MMLongBench-Doc, the 6 administration/industry documents (96 pages, 59 questions, 15 unanswerable).
- **Baselines:** the PDF text layer (only exists for digital PDFs), RapidOCR (PP-OCR) on the same images, and Patram used as a plain text reader of that OCR or text layer.
- **Metrics with 95% bootstrap intervals:** page recall@k, answer correctness (rule-based keys, no LLM judge), citation accuracy, correct and false "not found", silent errors (wrong and unflagged). One command, `python evaluate.py`, prints every number from the committed results, no GPU.

## 4. Results
| | Clean PDF | Phone photo |
|---|---|---|
| Words lost by RapidOCR (WER vs text layer) | 33.5% | 65.7% |
| Page numbers kept: RapidOCR | 92.9% | 69.1% |
| Page numbers kept: Patram full read (62-page sample) | {md_clean} | {md_photo} |
| Search R@3, my policy: PDF text layer · RapidOCR · Patram card | 92.4% · 90.9% · {card_clean_r3} | n/a · 69.7% · {card_photo_r3} |
| Correct answers: Patram on images (P1) vs Patram on OCR text (P2) | {p1_clean} vs {p2_clean} | {p1_photo} vs {p2_photo} |
| "Not found" on unanswerable questions (P1) | {abst_clean} | {abst_photo} |
| Silent errors (P1) | {silent_clean} | {silent_photo} |

**Hindi:** R@3 with Hindi questions as is {hi_r3}, translated {hi2en_r3}, English {en_r3}. **MMLongBench-Doc:** {mmlb_p1} correct with Patram on page images vs {mmlb_p3} on the text layer; {mmlb_abst} correct "not found". **Speed and cost:** {card_spp} s per page to build a card on 2× T4 (fp16), {cost_1k} per 1,000 pages at cloud rates; a policy of 50 pages is indexed in about {min_50} minutes, once.

## 5. Failures (honest account)
{failures}

## 6. Next steps
Real phone-photo test set (folds, glare, hands) from volunteers; policy schedules (personal data masked with OCR 3.0 at reading time); more Indian languages for the answer (IndicTrans2 covers 22); a WhatsApp front end; packaging for insurers and TPAs to run on their own servers, so policyholder data stays in India.
