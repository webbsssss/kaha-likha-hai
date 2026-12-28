"""Build the 2-page write-up from the results: docs/writeup.html -> docs/writeup.pdf

    python scripts/make_writeup.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

CSS = """
@page { size: A4; margin: 11mm 12mm; }
body { font-family: 'Segoe UI', 'Nirmala UI', sans-serif; font-size: 9.6pt; line-height: 1.32; color: #111; }
h1 { font-size: 16pt; margin: 0 0 2px; } h2 { font-size: 11pt; margin: 9px 0 3px; color: #0b3d2e; }
.sub { font-size: 9.6pt; color: #444; margin-bottom: 4px; }
table { border-collapse: collapse; width: 100%; font-size: 8.8pt; margin: 3px 0; table-layout: fixed; }
td, th { border-bottom: 1px solid #ccc; padding: 2.5px 4px; text-align: left; vertical-align: top; }
th { background: #eef3ef; } td.n { text-align: right; white-space: nowrap; font-weight: 600; }
ul { margin: 2px 0 2px 16px; padding: 0; } li { margin: 1px 0; } p { margin: 3px 0; }
.small { font-size: 8.2pt; color: #333; }
"""


def main() -> None:
    from render import render

    h = json.loads((ROOT / "results" / "headline.json").read_text(encoding="utf-8"))
    ci = h.get("ci", {})
    fail = json.loads((ROOT / "results" / "failures.json").read_text(encoding="utf-8")) \
        if (ROOT / "results" / "failures.json").exists() else {}
    main_f = (fail.get("insurance|F1|photo|en") or fail.get("insurance|P1|photo|en") or {}).get("counts", {})
    fails_line = ", ".join(f"{n} {k}" for k, n in sorted(main_f.items(), key=lambda kv: -kv[1]) if not k.startswith("ok"))
    real_li = "The phone photos are simulated; real photos (folds, glare, fingers) are harder. Labels come from the text layer."
    if h.get("real_ocr_wer"):
        real_li = (f"<b>Real photos</b> ({h['real_ocr_pages']} printed pages photographed by a teammate): RapidOCR word error "
                   f"{h['real_ocr_wer']} vs {h['sim_ocr_wer_same']} on our simulated photos of the same pages; body-text "
                   f"numbers kept {h['real_ocr_nums_body']} vs {h['sim_ocr_nums_body']}, so the simulation is the harsher "
                   f"test (real photos lose footer small print and sideways tables)")
        if h.get("img_real_correct"):
            real_li += (f"; answers ({h['real_n']} questions): Patram on the photo {h['img_real_correct']} vs OCR text "
                        f"{h['ocr_real_correct']}")
        real_li += ". Labels come from the text layer."
    html = f"""<html><head><meta charset='utf-8'><style>{CSS}</style></head><body>
<h1>Kaha Likha Hai? · कहाँ लिखा है? (Where is it written?)</h1>
<div class='sub'>Ask your health insurance policy a question in Hindi or English; get the answer with the page it is written on,
or “not written here”. Track 2 (Read, then retrieve) · Vaibhav Gupta, Anumit Bajpai · github.com/webbsssss/kaha-likha-hai · every answer with its page: huggingface.co/spaces/beingwebs/kaha-likha-hai-results</div>

<h2>1. Problem and user</h2>
<p>India rejected <b>29.5 lakh health insurance claims in FY25</b> (about 8,500 a day); waiting periods and exclusions are top
reasons (IRDAI data, Moneycontrol). The clauses that decide a claim sit in 25–85 pages of English, often in tables, and about 1 in
10 Indians speaks English. Many families hold only the printed policy kit, so the realistic input is a <b>phone photo</b>: it has no
text layer, and classic OCR breaks on it. Users: policyholders and the relatives helping them, hospital TPA desks, CSC operators.</p>

<h2>2. Approach (Patram does all the reading)</h2>
<ul>
<li><b>Read:</b> Patram 1.5 turns each page image into a <i>card</i> with an OCR 3.0 prompt (topics with clause numbers, every limit,
amount and period copied with its label, and what was unclear). Same path for a digital PDF and a phone photo.</li>
<li><b>Find:</b> fused search: BM25 over the card plus the page text (PDF text layer, or OCR of the photo), and BharatGen
<b>Param2-Embedding-1.4B</b> by meaning; reciprocal rank fusion gives the top 3 pages. Hindi questions are also translated with
IndicTrans2 for the keyword half.</li>
<li><b>Answer:</b> Patram reads the 3 page images and returns JSON {{answer, image, exact quote}} or <b>NOT_FOUND</b> (abstention).
The quote is boxed on the PDF page; the answer goes back to Hindi with every number restored exactly as printed.</li>
</ul>

<h2>3. Evaluation design</h2>
<p><b>Our set:</b> 7 public policy documents from 5 insurers, <b>281 pages</b>, each also as a simulated phone photo (tilt, uneven light,
blur, noise, WhatsApp JPEG; seeded). <b>77 questions in English and Hindi</b>, 11 not answerable from the document. Gold pages are
defined by evidence patterns over the text layer (auditable); questions written from the policy text and reviewed one by one by a native Hindi speaker on the team (15 of 77 answers made more precise). <b>Public benchmark:</b> MMLongBench-Doc, the 6 administration/industry documents (96 pages, 59 questions, 15 unanswerable).
<b>Baselines:</b> PDF text layer; RapidOCR (PP-OCR) on the same images; Patram used as a text reader of that OCR/text.
<b>Scoring:</b> rule-based answer keys (every expected number or polarity must appear; no LLM judge), page recall@3, citation
accuracy, correct “not found”, silent errors (wrong and unflagged); 95% bootstrap intervals. <code>python evaluate.py</code> reprints
everything from committed results without a GPU.</p>

<h2>4. Results</h2>
<table><colgroup><col style='width: 62%'><col style='width: 17%'><col style='width: 21%'></colgroup>
<tr><th>Measure</th><th>Clean PDF</th><th>Phone photo</th></tr>
<tr><td>Words lost by RapidOCR (WER vs text layer, 281 pages)</td><td class='n'>{h['ocr_wer_clean']}</td><td class='n'>{h['ocr_wer_photo']}</td></tr>
<tr><td>Numbers on the page kept (62-page sample): RapidOCR → Patram Markdown</td><td class='n'>93% → {h['md_nums_clean']}</td>
    <td class='n'>{h['ocr_nums_photo_sample']} → {h['md_nums_photo']}</td></tr>
<tr><td>Right page in top 3, English (BM25 text layer / OCR → fused with Patram card)</td><td class='n'>{h['r3_text_clean']} → {h['r3_fused_clean_en']}</td>
    <td class='n'>{h['r3_ocr_photo']} → {h['r3_fused_photo_en']}</td></tr>
<tr><td>Right page in top 3, Hindi question: as is (Param2) · translated</td><td class='n'>–</td>
    <td class='n'>{h['r3_fused_photo_hi']} · {h['r3_fused_photo_hi2en']}</td></tr>
<tr><td>Correct answers: Patram reads page images vs Patram reads text (text layer on PDFs, OCR on photos)</td>
    <td class='n'>{h['img_clean_correct']} vs {h['txt_clean_correct']}</td><td class='n'>{h['img_photo_correct']} vs {h['ocr_photo_correct']}</td></tr>
<tr><td>Correct answers with Hindi questions (translated), photos</td><td class='n'>–</td><td class='n'>{h['img_photo_hi_correct']}</td></tr>
<tr><td>“Not written here” on the 11 unanswerable questions (image vs OCR text)</td><td class='n'>{h['img_clean_abstain']}</td>
    <td class='n'>{h['img_photo_abstain']} vs {h['ocr_photo_abstain']}</td></tr>
<tr><td>Silent errors (wrong and unflagged), image vs OCR text</td><td class='n'>–</td><td class='n'>{h['img_photo_silent']} vs {h['ocr_photo_silent']}</td></tr>
<tr><td>MMLongBench-Doc: correct, page images vs text layer · correct “not found”</td>
    <td class='n' colspan='2'>{h['mmlb_img_correct']} vs {h['mmlb_txt_correct']} · {h['mmlb_img_abstain']} vs {h['mmlb_txt_abstain']}</td></tr>
</table>
<p class='small'><b>Speed and cost</b> (2× T4 fp16, free Kaggle): {h['card_s_per_page']} s per page for a card, {h['md_s_per_page']} s for full Markdown ({h['card_tokens']} vs {h['md_tokens']} output tokens); {h['cost_per_1000']} per 1,000 pages at $0.70/h; a 50-page policy is indexed once in about {h['minutes_50_pages']} min, then each answer takes about {h['answer_s']} s. 95% intervals: photo answers image {ci.get('img_photo_correct', 'n/a')}, OCR text {ci.get('ocr_photo_correct', 'n/a')};
clean image {ci.get('img_clean_correct', 'n/a')}, text layer {ci.get('txt_clean_correct', 'n/a')}. Small set (66 answerable): read
differences with their intervals.</p>
<p><b>Findings.</b> (1) <b>Phone photos:</b> Patram reading the page image answers {h['img_photo_correct']} correctly vs {h['ocr_photo_correct']} when it reads OCR text ({h['photo_comparison']}; {h['photo_diff']}), with fewer silent errors ({h['img_photo_silent']} vs {h['ocr_photo_silent']}). OCR keeps {h['ocr_nums_photo_sample']} of a photographed page's numbers; Patram keeps {h['md_nums_photo']}. (2) <b>Clean digital PDFs:</b> the PDF's own text layer is as good as the image ({h['img_clean_correct']} vs {h['txt_clean_correct']}; {h['clean_diff']}), so the gain is specific to photos and scans. (3) <b>MMLongBench-Doc</b> (charts, figures, layout): image reading wins clearly, {h['mmlb_img_correct']} vs {h['mmlb_txt_correct']} ({h['mmlb_diff']}). (4) The card alone is a weak search index ({h['r3_card_clean']} R@3 on clean pages vs {h['r3_text_clean']} for the text layer); card + page text is the best index on photos ({h['r3_fused_photo_en']}). Hindi questions, translated, are answered {h['img_photo_hi_correct']} correctly vs {h['img_photo_correct']} in English ({h['hindi_diff']}): a small gap, mostly from translation. (5) Trade-off: reading images answers more often, so it says &ldquo;not found&rdquo; on fewer unanswerable questions ({h['img_photo_abstain']} vs {h['ocr_photo_abstain']} on photos).</p>

<p><b>Trust check and scorer audit.</b> The app checks that Patram's quote and every number in its answer are on the cited page (<code>kaha/trust.py</code>). On digital PDFs this verifies {h['trust_clean_verified']} of answers, {h['trust_clean_acc']} of them correct, and cuts silent errors {h['trust_clean_silent']}; on photos only numbers can be checked, so it confirms them ({h['trust_photo_acc']} correct among verified) but catches no extra errors. We re-read {h['audit'].split('/')[1]} random scored answers against the policy text: the scorer agreed on {h['audit']} (after fixing one list rule the audit exposed). Scoring the answer text alone, photos still favour the image ({h['strict_img_photo']} vs {h['strict_ocr_photo']}).</p>

<h2>5. Failures (honest account)</h2>
<ul>
<li>Main pipeline on photos: {fails_line or 'see results/failures.json'}. A teammate ran the judge notebook on a fresh Kaggle account: it worked end to end once a missing package was added (fixed). Search misses dominate: when the right page is not in the top 3,
Patram cannot recover; multi-page answers (a clause plus a table elsewhere) are the hardest.</li>
<li>MMLongBench-Doc: questions about page position (“on the last page”, “page two”) and near-miss dates (2020 vs 2012) get confident
wrong answers, because search does not know page order and Patram matches the nearest event. Counting questions across many
pictures also fail.</li>
<li>Hindi as typed by users mixes scripts; pure-Devanagari queries give keyword search nothing to match, so they rely on Param2.</li>
<li>{real_li}</li>
</ul>

<h2>6. Impact and next steps</h2>
<p>Free for families in their language; for insurers, TPAs and hospital desks it runs on their own servers on open weights (2× T4 or one
24 GB GPU), so policyholder data stays in India. Next: a real-photo test set from volunteers; page-number-aware search and a
check that every number in the question appears in the quote (catches the date errors above); answers in all 22 languages with
IndicTrans2; a WhatsApp front end.</p>
</body></html>"""
    out = ROOT / "docs" / "writeup.html"
    out.write_text(html, encoding="utf-8")
    render("pdf", str(out), str(ROOT / "docs" / "writeup.pdf"))
    from pypdf import PdfReader

    n = len(PdfReader(str(ROOT / "docs" / "writeup.pdf")).pages)
    print(f"wrote docs/writeup.pdf: {n} pages" + ("  ** OVER 2 PAGES **" if n > 2 else ""))


if __name__ == "__main__":
    main()
