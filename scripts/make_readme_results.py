"""Replace the README section between <!-- RESULTS --> markers with the current numbers.

    python scripts/make_readme_results.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    h = json.loads((ROOT / "results" / "headline.json").read_text(encoding="utf-8"))
    ci = h.get("ci", {})
    fail = json.loads((ROOT / "results" / "failures.json").read_text(encoding="utf-8")) \
        if (ROOT / "results" / "failures.json").exists() else {}
    counts = (fail.get("insurance|F1|photo|en") or fail.get("insurance|P1|photo|en") or {}).get("counts", {})
    live_line = ""
    pt = ROOT / "results" / "kaggle" / "kaha-pipeline-test" / "pipeline_test.json"
    if pt.exists():
        res = json.loads(pt.read_text(encoding="utf-8"))
        answers = res.get("pdf_answers", [])
        shown = "; ".join(f"“{r['question'][:48]}” → {('p' + r['cited_page'].split('#p')[1] + ': ') if r.get('cited_page') and r.get('found') else ''}"
                          f"{r['answer'][:70]}" for r in answers)
        live_line = (f"\n**Live system test** (`kaha/pipeline.py`, the code behind `app.py --live`, `ask.py` and the "
                     f"notebook, on Kaggle 2× T4): models loaded in {res.get('load_s')} s; Patram read 12 pages of the "
                     f"public Arogya Sanjeevani PDF in {res.get('read_pdf_s')} s; answers: {shown}. "
                     f"Full output: `results/kaggle/kaha-pipeline-test/pipeline_test.json`.")
    real_line = ""
    if h.get("real_ocr_wer"):
        real_line = (f"\n**Real phone photos.** A teammate printed the Arogya Sanjeevani policy and photographed "
                     f"{h['real_ocr_pages']} pages with his phone (`data/real_photos/`, matched to pages automatically by "
                     f"`scripts/real_photos_prepare.py`). RapidOCR on these photos: word error {h['real_ocr_wer']} (our simulated "
                     f"photos of the same pages: {h['sim_ocr_wer_same']}; clean renders: {h['clean_ocr_wer_same']}). Numbers in "
                     f"the body text kept: {h['real_ocr_nums_body']} (simulated {h['sim_ocr_nums_body']}; clean "
                     f"{h['clean_ocr_nums_body']}); counting all numbers, {h['real_ocr_nums']} vs {h['sim_ocr_nums_same']} vs "
                     f"{h['clean_ocr_nums_same']}, because the real photos lose the tiny footer print and one table page "
                     f"photographed sideways. So our simulated photos are much harsher on words but slightly kinder on "
                     f"numbers than real ones.")
        if h.get("img_real_correct"):
            real_line += (f" Answers ({h['real_n']} questions whose evidence pages were photographed, "
                          f"{h['real_answerable']} answerable): Patram reading the photo is correct on {h['img_real_correct']} vs "
                          f"{h['ocr_real_correct']} when it reads the OCR text of the same pages ({h['real_diff']}); the same "
                          f"questions on simulated photos: {h['img_sim_same_q']}. Hindi questions (translated): "
                          f"{h['img_real_hi_correct']}. Silent errors {h['img_real_silent']} vs {h['ocr_real_silent']}. "
                          f"A small set: read it as a check that the simulated result carries over to real photos.")
        rs = h.get("real_search", {})
        if rs.get("real|en"):
            real_line += (f" Finding the page (fused search, right page in the top 3, the {rs['real|en'].split('/')[1]} "
                          f"answerable questions whose pages were photographed): real photos {rs['real|en']}, our simulated "
                          f"photos of the same pages {rs.get('photo|en', 'n/a')}, clean PDF {rs.get('clean|en', 'n/a')}; with the "
                          f"Hindi question translated: {rs.get('real|hi2en', 'n/a')}, {rs.get('photo|hi2en', 'n/a')} and "
                          f"{rs.get('clean|hi2en', 'n/a')}." if not h.get("img_real_correct") else
                          f" Finding the page on the real photos (fused search, top 3): {rs['real|en']} in English, "
                          f"{rs.get('real|hi2en', 'n/a')} with the Hindi question translated.")
        real_line += "\n"
    block = f"""<!-- RESULTS -->
All numbers below are printed by `python evaluate.py` from the files in `results/` (95% bootstrap intervals in the
output). 66 answerable + 11 unanswerable questions; 281 pages; phone photos simulated.

**Reading (reference = PDF text layer).**

| | Clean render | Phone photo |
|---|---|---|
| RapidOCR word error rate (281 pages) | {h['ocr_wer_clean']} | {h['ocr_wer_photo']} |
| Numbers on the page kept, RapidOCR → Patram 1.5 Markdown (62-page sample) | 93% → {h['md_nums_clean']} | {h['ocr_nums_photo_sample']} → {h['md_nums_photo']} |

**RQ1 + RQ2: finding the right page (recall@3, "my policy" mode).**

| Index | Clean PDF | Phone photo |
|---|---|---|
| BM25 on PDF text layer / RapidOCR text | {h['r3_text_clean']} | {h['r3_ocr_photo']} |
| BM25 on Patram card alone | – | {h['r3_card_photo']} |
| **Fused: BM25 on card + page text, Param2 on page text (ours)**, English question | {h['r3_fused_clean_en']} | {h['r3_fused_photo_en']} |
| Fused, Hindi question as typed (Param2 does the cross-language match) | – | {h['r3_fused_photo_hi']} |
| Fused, Hindi question translated with IndicTrans2 | – | {h['r3_fused_photo_hi2en']} |

Finding: the card alone is a weak index (it keeps the facts but drops the page's wording); card **plus** page text is the best
index we tested, and on photos it beats OCR text alone.

**RQ3: Patram reading the page image vs Patram reading text** (photos: {h['photo_comparison']}).

| | Clean PDF | Phone photo |
|---|---|---|
| Correct, Patram reads the page images | {h['img_clean_correct']} | {h['img_photo_correct']} |
| Correct, Patram reads the text (text layer / RapidOCR) | {h['txt_clean_correct']} | {h['ocr_photo_correct']} |
| Correct "not written here" on unanswerable (image) | {h['img_clean_abstain']} | {h['img_photo_abstain']} |
| Silent errors, image vs OCR text | – | {h['img_photo_silent']} vs {h['ocr_photo_silent']} |
| Correct with Hindi questions (translated), image | – | {h['img_photo_hi_correct']} |

Intervals: photo image {ci.get('img_photo_correct', 'n/a')}, photo OCR text {ci.get('ocr_photo_correct', 'n/a')},
clean image {ci.get('img_clean_correct', 'n/a')}, clean text layer {ci.get('txt_clean_correct', 'n/a')}.
{real_line}
**Public benchmark, MMLongBench-Doc** (6 administration/industry documents, 96 pages, 59 questions; search on the text layer):
Patram on page images {h['mmlb_img_correct']} correct vs Patram on the text layer {h['mmlb_txt_correct']}; correct "not found"
{h['mmlb_img_abstain']} vs {h['mmlb_txt_abstain']}. Scored with our rule-based checker, not the official GPT-4o protocol.

**Trust check** (`kaha/trust.py`; the app shows it as a badge). Is the answer really on the cited page? On digital PDFs the
quote and every number must be on the page: it verifies {h['trust_clean_verified']} of answerable questions, {h['trust_clean_acc']}
of verified answers are correct, and silent errors go {h['trust_clean_silent']}. On photos only the numbers can be checked
(OCR garbles whole lines): {h['trust_photo_verified']} verified, {h['trust_photo_acc']} correct among them, silent errors
{h['trust_photo_silent']}. So the check helps on PDFs; on photos it confirms the numbers but cannot catch more errors.

**Is the scorer right?** We re-read {h['audit'].split('/')[1]} randomly sampled scored answers against the policy text
(`scripts/audit_scorer.py`, `docs/scorer_audit.csv`): the automatic verdict agreed on {h['audit']}, after fixing one rule the
audit exposed (an over-long list was counted as correct on MMLongBench-Doc). Reading the answer text alone, without the quote
shown next to it, photo answers are {h['strict_img_photo']} (image) vs {h['strict_ocr_photo']} (OCR text): the gap holds.

**Speed and cost (Kaggle 2× T4, fp16):** {h['card_s_per_page']} s per page for a card ({h['card_tokens']} output tokens),
{h['md_s_per_page']} s for full Markdown ({h['md_tokens']} tokens); {h['cost_per_1000']} per 1,000 pages at a $0.70/h rate for
two T4s; a 50-page policy is indexed once in about {h['minutes_50_pages']} minutes.

**Failures (main pipeline, photos):** {", ".join(f"{n} {k}" for k, n in counts.items()) or "see results/failures.json"}.
Examples with pages: `python scripts/failures.py`.
{live_line}
<!-- /RESULTS -->"""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    real_bullet = (f"\n- On **real phone photos** of a printed policy ({h['real_ocr_pages']} pages, {h['real_n']} questions), Patram "
                   f"reading the photo answers {h['img_real_correct']} correctly vs {h['ocr_real_correct']} with OCR text "
                   f"({h['real_diff']}; a small check)."
                   if h.get("img_real_correct") else "")
    glance = f"""<!-- GLANCE -->
**At a glance** (281 pages of 7 real policies, 77 questions in Hindi and English, phone photos simulated):
- On phone photos, classic OCR keeps {h['ocr_nums_photo_sample']} of a page's numbers; **Patram 1.5 keeps {h['md_nums_photo']}**.
- Patram reading the photo answers **{h['img_photo_correct']}** correctly vs {h['ocr_photo_correct']} when it reads OCR text
  ({h['photo_comparison']}: {h['photo_diff']}), with fewer silent errors ({h['img_photo_silent']} vs {h['ocr_photo_silent']}).{real_bullet}
- Hindi questions (translated with IndicTrans2) are answered correctly {h['img_photo_hi_correct']} of the time vs {h['img_photo_correct']} in English ({h['hindi_diff']}); on the public MMLongBench-Doc
  benchmark, image reading beats the text layer {h['mmlb_img_correct']} vs {h['mmlb_txt_correct']} ({h['mmlb_diff']}).
- Free to run: {h['card_s_per_page']} s per page on Kaggle's 2× T4, {h['cost_per_1000']} per 1,000 pages at cloud rates.
- **Browse every answer with its boxed page:** [results explorer](https://huggingface.co/spaces/beingwebs/kaha-likha-hai-results)
- Video (2:57, narrated by Anumit Bajpai): [docs/video.mp4](docs/video.mp4) · Write-up: [docs/writeup.pdf](docs/writeup.pdf) · Try your own policy:
  [notebooks/try_your_policy.ipynb](notebooks/try_your_policy.ipynb)
<!-- /GLANCE -->"""
    if "<!-- GLANCE -->" in readme:
        readme = re.sub(r"<!-- GLANCE -->.*?<!-- /GLANCE -->", glance, readme, flags=re.S)
    else:
        readme = readme.replace("## The problem", glance + "\n\n## The problem", 1)
    if "<!-- RESULTS -->" in readme:
        readme = re.sub(r"<!-- RESULTS -->.*?<!-- /RESULTS -->", block, readme, flags=re.S)
    else:
        readme = readme.replace("### Results\n", "### Results\n\n" + block + "\n", 1)
    (ROOT / "README.md").write_text(readme, encoding="utf-8")
    print("README results updated")


if __name__ == "__main__":
    main()
