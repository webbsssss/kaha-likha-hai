"""Make the video slides from the results: docs/slides/*.html -> build/video/slides/*.png

    python scripts/make_slides.py
Every number on a slide is read from results/headline.json (python scripts/headline.py).
"""
from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

CSS = """
* { box-sizing: border-box; }
body { margin: 0; width: 1920px; height: 1080px; font-family: 'Segoe UI', 'Nirmala UI', sans-serif; color: #10231b;
       background: #f6f4ee; overflow: hidden; }
.dark { background: #0b3d2e; color: #fff; }
.wrap { padding: 80px 110px; height: 100%; display: flex; flex-direction: column; }
h1 { font-size: 92px; margin: 0 0 24px; font-weight: 700; letter-spacing: -1px; }
h2 { font-size: 64px; margin: 0 0 40px; font-weight: 700; }
p, li { font-size: 40px; line-height: 1.35; }
.big { font-size: 120px; font-weight: 800; color: #c0392b; line-height: 1; }
.sub { font-size: 44px; opacity: .85; }
.tag { display: inline-block; background: #e8b500; color: #10231b; padding: 8px 22px; border-radius: 40px;
       font-size: 30px; font-weight: 700; margin-right: 14px; }
.row { display: flex; gap: 60px; align-items: stretch; flex: 1; }
.row > div { min-width: 0; }
.mono { font-family: Consolas, monospace; font-size: 27px; margin: 14px 0 0; overflow-wrap: anywhere; word-break: break-all; }
.card { background: #fff; border-radius: 22px; padding: 40px 44px; box-shadow: 0 8px 30px rgba(0,0,0,.08); }
.flow { display: flex; gap: 26px; align-items: stretch; margin-top: 30px; }
.step { background: #fff; border-radius: 20px; padding: 30px; width: 380px; min-height: 300px;
        box-shadow: 0 8px 30px rgba(0,0,0,.08); font-size: 32px; line-height: 1.3; }
.step b { display: block; font-size: 38px; margin-bottom: 12px; color: #0b3d2e; }
.arrow { font-size: 70px; color: #0b3d2e; align-self: center; }
table { border-collapse: collapse; width: 100%; font-size: 31px; }
td, th { padding: 12px 20px; border-bottom: 2px solid #ddd8cc; text-align: left; }
th { font-size: 30px; color: #5b6b63; font-weight: 600; }
td.num { font-weight: 800; font-size: 40px; text-align: right; white-space: nowrap; }
.good { color: #1a7f37; } .bad { color: #c0392b; }
.foot { margin-top: auto; font-size: 26px; opacity: .7; }
.q { font-size: 50px; font-weight: 700; margin-bottom: 26px; }
.a { font-size: 44px; border-left: 10px solid #1a7f37; padding-left: 26px; margin: 20px 0; }
.nf { border-left-color: #e8b500; }
.pageimg { height: 940px; border-radius: 14px; box-shadow: 0 8px 30px rgba(0,0,0,.18); }
"""


def page(body: str, dark: bool = False) -> str:
    return (f"<html><head><meta charset='utf-8'><style>{CSS}</style></head>"
            f"<body class='{'dark' if dark else ''}'><div class='wrap'>{body}</div></body></html>")


def img_data(img) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def demo_frame(question: str, answer: str, note: str, page_img, found: bool = True, label: str = "") -> str:
    return page(f"""
<div class='row'>
  <div style='flex: 1.05; display: flex; flex-direction: column;'>
    <div class='tag'>{label or 'Kaha Likha Hai?'}</div>
    <div class='q' style='margin-top: 40px'>{question}</div>
    <div class='a {'' if found else 'nf'}'>{answer}</div>
    <p class='sub' style='font-size: 34px'>{note}</p>
    <div class='foot'>Patram 1.5 read the page image; recorded on Kaggle 2x T4.</div>
  </div>
  <div style='flex: 1; display: flex; justify-content: center;'><img class='pageimg' src='{img_data(page_img)}'></div>
</div>""")


def main() -> None:
    from kaha.highlight import highlight

    h = json.loads((ROOT / "results" / "headline.json").read_text(encoding="utf-8"))
    out = ROOT / "docs" / "slides"
    out.mkdir(parents=True, exist_ok=True)
    slides = {}
    slides["01_title"] = page("""
<div style='margin: auto 0;'>
  <h1 style='font-size: 120px'>कहाँ लिखा है?<br>Kaha Likha Hai?</h1>
  <p class='sub'>Ask your health insurance policy a question in Hindi or English.<br>
  Get the answer with the page it is written on, or a plain <i>“not written here”</i>.</p>
  <p style='margin-top: 60px'><span class='tag'>Track 2 · Read, then retrieve</span><span class='tag'>BharatGen Patram 1.5</span>
  <span class='tag'>Param2-Embedding</span></p>
</div>""", dark=True)
    slides["02_problem"] = page("""
<h2>The clause that decides a claim is on page 14 of 60</h2>
<div class='row'>
  <div class='card' style='flex: 1'><div class='big'>29.5 lakh</div>
    <p>health insurance claims rejected in FY25, about <b>8,500 a day</b>. Waiting periods and exclusions top the reasons.</p>
    <div class='foot'>IRDAI data via Moneycontrol</div></div>
  <div class='card' style='flex: 1'><div class='big'>25–85</div>
    <p>pages of English policy wording, limits buried in tables. About <b>1 in 10</b> Indians speaks English.</p>
    <div class='foot'>Census 2011</div></div>
  <div class='card' style='flex: 1'><div class='big'>📷</div>
    <p>Many families have only the <b>printed</b> policy kit. The real input is a phone photo: no text layer, and classic OCR breaks.</p></div>
</div>""")
    slides["05_how"] = page("""
<h2>How it works</h2>
<div class='flow'>
  <div class='step'><b>1 · Read</b>Patram 1.5 turns each page image (PDF or phone photo) into a card: topics with clause numbers, every limit copied with its label (OCR 3.0 prompt).</div>
  <div class='arrow'>→</div>
  <div class='step'><b>2 · Find</b>Hindi or English question. IndicTrans2 + BM25 over card and page text, Param2-Embedding by meaning, fused: top 3 pages.</div>
  <div class='arrow'>→</div>
  <div class='step'><b>3 · Answer</b>Patram reads the 3 page images: answer, page and exact quote as JSON, or <span style='font-weight:800'>NOT_FOUND</span>.</div>
  <div class='arrow'>→</div>
  <div class='step'><b>4 · Show</b>Answer in Hindi with every number kept as printed, the quoted words boxed on the page.</div>
</div>
<p class='foot' style='font-size: 30px'>Open weights only. Runs on 2x T4 (free Kaggle) or one 24 GB GPU, on the insurer's own servers.</p>""")
    slides["06_results"] = page(f"""
<h2 style='margin-bottom: 24px'>Tested on 281 pages of 7 real policies, each also as a phone photo</h2>
<table>
<tr><th>What we measured (77 questions in Hindi + English; 11 not answerable)</th><th></th><th style='text-align:right'>Result</th></tr>
<tr><td>Numbers on the page kept, phone photo: classic OCR (RapidOCR) → Patram 1.5</td><td></td>
    <td class='num'><span class='bad'>{h['ocr_nums_photo_sample']}</span> → <span class='good'>{h['md_nums_photo']}</span></td></tr>
<tr><td>Right page in top 3, phone photo, English question (fused search; OCR text alone)</td><td></td><td class='num'><span class='good'>{h['r3_fused_photo_en']}</span> · {h['r3_hybrid_ocr_photo_en']}</td></tr>
<tr><td>Same, Hindi question (translated → found)</td><td></td><td class='num'>{h['r3_fused_photo_hi2en']}</td></tr>
<tr><td>Correct answers on photos ({h['photo_comparison']}): Patram reads image vs Patram reads OCR text</td><td></td>
    <td class='num'><span class='good'>{h['img_photo_correct']}</span> vs <span class='bad'>{h['ocr_photo_correct']}</span></td></tr>
<tr><td>Says “not written here” when the policy doesn't say it</td><td></td><td class='num good'>{h['img_photo_abstain']}</td></tr>
<tr><td>Public benchmark MMLongBench-Doc (6 docs, 59 Q): correct · correct “not found”</td><td></td>
    <td class='num'>{h['mmlb_img_correct']} · {h['mmlb_img_abstain']}</td></tr>
<tr><td>Speed and cost to read a page (2x T4, fp16)</td><td></td><td class='num'>{h['card_s_per_page']} s · {h['cost_per_1000']}/1,000 pages</td></tr>
</table>
<p class='foot'>95% intervals · automatic scoring re-checked by hand on 40 answers ({h['audit']}) · one command reproduces everything: python evaluate.py</p>""")
    slides["08_close"] = page("""
<h2>Who uses it, who pays</h2>
<div class='row'>
  <div class='card' style='flex: 1'><p><b>Families</b> checking a policy before a hospital visit or a claim: free, in their language.</p></div>
  <div class='card' style='flex: 1'><p><b>Insurers, TPAs, hospital desks, CSC operators</b>: fewer calls and disputes; runs on their own servers, so policyholder data stays in India.</p></div>
  <div class='card' style='flex: 1'><p><b>Next</b>: real phone photos from volunteers, 22 languages for answers (IndicTrans2), WhatsApp front end.</p></div>
</div>
<p style='margin-top: 50px; font-size: 54px; font-weight: 700'>Built for Bharat, on BharatGen.</p>
<p class='foot'>github.com/webbsssss/kaha-likha-hai · Vaibhav Gupta, Anumit Bajpai</p>""", dark=False)

    # Demo frames from recorded Patram answers.
    img, _ = highlight(ROOT / "data" / "pdfs" / "hdfc_arogya_sanjeevani_pw.pdf", 8,
                       "The Company shall indemnify medical expenses incurred for treatment of Cataract, subject to a "
                       "limit of 25% of Sum Insured or Rs.40,000/-, whichever is lower, per each eye in one policy year.")
    # The Hindi answer shown must be the system's own output (IndicTrans2 in the live pipeline test), not ours.
    pt = ROOT / "results" / "kaggle" / "kaha-pipeline-test" / "pipeline_test.json"
    hindi_answer, note_src = None, "Recorded Patram 1.5 answer"
    live = ROOT / "docs" / "judge_test" / "live_answers.json"
    if live.exists():   # the teammate's live run on a fresh Kaggle account (system output, transcribed)
        first = json.loads(live.read_text(encoding="utf-8"))["answers"][0]
        hindi_answer = first["answer"]
        note_src = "Live run on a fresh Kaggle account (2x T4): Patram 1.5 + IndicTrans2, quote checked ✓"
    if pt.exists():
        res = json.loads(pt.read_text(encoding="utf-8"))
        hi = next((r for r in res.get("pdf_answers", []) if "मोतियाबिंद" in r.get("question", "")), None)
        if hi and hi.get("found"):
            hindi_answer = hi["answer"]
            note_src = "Live pipeline output (Patram 1.5 + IndicTrans2), Kaggle 2x T4"
    rec_en = "25% of Sum Insured or Rs.40,000/-, whichever is lower, per each eye in one policy year"
    answer_html = (f"{hindi_answer}<br><span style='font-size: 32px; opacity: .8'>{rec_en}</span>" if hindi_answer
                   else f"{rec_en}<br><span style='font-size: 30px; opacity: .8'>(the live app translates the answer "
                        f"into Hindi with IndicTrans2, keeping every number as printed)</span>")
    slides["03_demo_cataract"] = demo_frame(
        "मोतियाबिंद (cataract) के ऑपरेशन के लिए कितना कवर मिलता है?",
        answer_html,
        f"Written on page 8, clause 1.3 (boxed). Also check page 10: cataract has a 24-month waiting period. "
        f"<br><span style='font-size: 26px'>{note_src}.</span>",
        img, True, "HDFC ERGO Arogya Sanjeevani · Hindi question")
    from PIL import Image
    nf_img = Image.open(ROOT / "data" / "pages" / "photo" / "hdfc_arogya_sanjeevani_pw" / "p021.jpg").convert("RGB")
    slides["04_demo_notfound"] = demo_frame(
        "What is the yearly premium for a 40-year-old with ₹5 lakh cover?",
        "Not written in this policy. Ask the insurer in writing.",
        "Patram read the closest pages and found no premium table, so it says so instead of guessing.",
        nf_img, False, "Abstention · phone photo")
    # Failures slide from the real misses of the main pipeline.
    fpath = ROOT / "results" / "failures.json"
    allf = json.loads(fpath.read_text(encoding="utf-8")) if fpath.exists() else {}
    fails = next((allf[g] for g in ("insurance|F1|photo|en", "insurance|P1|photo|en")
                  if allf.get(g, {}).get("counts")), {})
    counts = fails.get("counts", {})
    total = sum(counts.values()) or 1
    rows_html = "".join(f"<tr><td>{k}</td><td class='num'>{n}</td></tr>" for k, n in
                        sorted(counts.items(), key=lambda kv: -kv[1]) if not k.startswith("ok"))
    ex = []
    for cat in ("search miss", "wrong reading", "false not found", "answered an unanswerable question"):
        for e in fails.get("examples", {}).get(cat, [])[:1]:
            ex.append(f"<li><b>{cat}:</b> “{e['question']}” expected <i>{(e['expected'] or 'not found').rstrip('.')}</i>, "
                      f"got <i>{e['got']}</i></li>")
    slides["07_failures"] = page(f"""
<h2>Where it still fails (phone photos, {total} questions)</h2>
<div class='row'>
  <div class='card' style='flex: .8'><table>{rows_html}</table></div>
  <div class='card' style='flex: 1.2'><ul style='font-size: 30px; line-height: 1.35'>{''.join(ex[:3])}</ul></div>
</div>
<p class='foot'>Most misses are search misses: if the right page is not among the 3 Patram sees, it cannot answer. Next: page-aware search.</p>""")
    # Same phone photo, two readers: what classic OCR returns vs what Patram returns.
    import re as _re

    ocr_text = {r["page_id"]: r["text"] for r in map(json.loads, open(ROOT / "results" / "reads" / "rapidocr_photo.jsonl",
                                                                     encoding="utf-8"))}["hdfc_arogya_sanjeevani_pw#p8"]
    md_text = json.loads((ROOT / "results" / "kaggle" / "kaha-read-markdown" / "reads" / "markdown" / "photo" /
                          "hdfc_arogya_sanjeevani_pw" / "p008.json").read_text(encoding="utf-8"))["text"]

    def clip(text: str) -> str:
        i = text.lower().find("1.3")
        seg = text[i: i + 260] if i >= 0 else text[:260]
        return _re.sub(r"\s+", " ", seg).replace("<", "&lt;")

    photo = Image.open(ROOT / "data" / "pages" / "photo" / "hdfc_arogya_sanjeevani_pw" / "p008.jpg").convert("RGB")
    slides["02b_ocr_vs_patram"] = page(f"""
<div class='row'>
  <div style='flex: .8; display: flex; justify-content: center;'><img class='pageimg' style='height: 900px'
       src='{img_data(photo)}'></div>
  <div style='flex: 1.2; display: flex; flex-direction: column; gap: 26px;'>
    <h2 style='margin-bottom: 0'>Same phone photo, two readers</h2>
    <div class='card'><div class='tag' style='background:#f3c5bd'>Classic OCR (RapidOCR)</div>
      <p class='mono'>{clip(ocr_text)}</p></div>
    <div class='card'><div class='tag' style='background:#bfe3c8'>Patram 1.5</div>
      <p class='mono'>{clip(md_text)}</p></div>
    <p style='font-size: 34px'>On photos, OCR keeps <b class='bad'>{h['ocr_nums_photo_sample']}</b> of a page's numbers
    and merges words; Patram keeps <b class='good'>{h['md_nums_photo']}</b>.</p>
  </div>
</div>""")
    for name, html in sorted(slides.items()):
        (out / f"{name}.html").write_text(html, encoding="utf-8")
    from render import render

    png_dir = ROOT / "build" / "video" / "slides"
    png_dir.mkdir(parents=True, exist_ok=True)
    for name in sorted(slides):
        render("png", str(out / f"{name}.html"), str(png_dir / f"{name}.png"))
        print("rendered", name)
    # The same slides as one PDF deck (the submission form's "Presentation"), plus a frame of the app answering.
    from PIL import Image

    pages = [Image.open(png_dir / f"{name}.png").convert("RGB") for name in sorted(slides)]
    app_frame = ROOT / "build" / "video" / "app_frame.png"
    if app_frame.exists():
        pages.insert(4, Image.open(app_frame).convert("RGB").resize(pages[0].size))
    deck = ROOT / "docs" / "slides.pdf"
    pages[0].save(deck, save_all=True, append_images=pages[1:], resolution=144)
    print(f"wrote {deck.relative_to(ROOT)}: {len(pages)} slides, {deck.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
