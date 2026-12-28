"""Build a static, no-server results explorer: build/explorer/index.html (+ page images).

    python scripts/make_explorer.py [--publish]     (--publish uploads it as a free static Hugging Face Space)

For every question: the English and Hindi wording, the expected answer, and what Patram 1.5 answered from page
images (clean PDF and phone photo), with the cited page shown and, for digital PDFs, the quoted words boxed.
"""
from __future__ import annotations

import argparse
import html
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "build" / "explorer"
GROUPS = [("clean", "P1|clean|en", "Patram reads the PDF page images"),
          ("photo", "F1|photo|en", "Patram reads the phone photos"),
          ("photo_hi", "F1|photo|hi2en", "Hindi question, phone photos")]


def parse(reply: str) -> dict:
    sys.path.insert(0, str(ROOT / "scripts"))
    from score_answers import parse_reply

    return parse_reply(reply)


def main() -> None:
    from PIL import Image

    from kaha.highlight import highlight

    ap = argparse.ArgumentParser()
    ap.add_argument("--publish", action="store_true")
    a = ap.parse_args()
    shutil.rmtree(OUT, ignore_errors=True)
    (OUT / "img").mkdir(parents=True)
    qs = [json.loads(line) for line in open(ROOT / "data" / "questions" / "questions.jsonl", encoding="utf-8")]
    scored = json.loads((ROOT / "results" / "answers_scored.json").read_text(encoding="utf-8"))
    detail = {d["job"]: d for d in scored["detail"]}
    recs = {}
    for f in sorted((ROOT / "results" / "kaggle").glob("*/answers.jsonl")):
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            recs.setdefault(r["job"], r)
    trust_file = ROOT / "results" / "trust_check.json"
    trust = {d["job"]: d["status"] for d in json.loads(trust_file.read_text(encoding="utf-8"))["detail"]} \
        if trust_file.exists() else {}
    rows = []
    for q in qs:
        cells = []
        for key, group, label in GROUPS:
            job = f"{q['qid']}|{group}"
            d, r = detail.get(job), recs.get(job)
            if not d or not r:
                cells.append(None)
                continue
            p = parse(r["reply"])
            cited = d["cited"]
            img_name = None
            if cited:
                doc, pg = cited.split("#p")
                img_name = f"{q['qid']}_{key}.jpg"
                if key == "clean":
                    im, _ = highlight(ROOT / "data" / "pdfs" / f"{doc}.pdf", int(pg), str(p.get("quote", "")))
                else:
                    im = Image.open(ROOT / "data" / "pages" / "photo" / doc / f"p{int(pg):03d}.jpg").convert("RGB")
                im.thumbnail((900, 1200))
                im.save(OUT / "img" / img_name, quality=72)
            verdict = ("correct" if d["correct"] and q["answerable"] else
                       "right to say not found" if (not q["answerable"] and d["abstained"]) else
                       "said not found" if d["abstained"] else "wrong")
            cells.append({"label": label, "answer": str(p.get("answer", "")), "quote": str(p.get("quote", "")),
                          "trust": trust.get(job, ""),
                          "cited": cited, "img": img_name, "verdict": verdict,
                          "gold_shown": bool(set(d["gold"]) & set(d["top_pages"]))})
        rows.append({"q": q, "cells": cells})

    def cell_html(c):
        if not c:
            return "<td class='na'>not run</td>"
        cls = {"correct": "ok", "right to say not found": "ok", "said not found": "nf", "wrong": "bad"}[c["verdict"]]
        img = (f"<a href='img/{c['img']}' target='_blank'><img src='img/{c['img']}' loading='lazy'></a>"
               if c["img"] else "")
        page = f"<div class='pg'>page {c['cited'].split('#p')[1]}</div>" if c["cited"] else ""
        if c.get("trust") == "verified":
            page += "<div class='pg' style='color:#1a7f37'>✓ quote and numbers found on the page</div>"
        elif c.get("trust") == "check the page":
            page += "<div class='pg' style='color:#9a6700'>⚠ check the page</div>"
        quote = f"<div class='quote'>\u201c{html.escape(c['quote'][:240])}\u201d</div>" if c["quote"] else ""
        return (f"<td class='{cls}'><div class='verdict'>{c['verdict']}</div><div class='ans'>"
                f"{html.escape(c['answer'][:300])}</div>{quote}{page}{img}</td>")

    body = []
    for row in rows:
        q = row["q"]
        exp = html.escape(q["answer"] or "Not stated in the policy: the right reply is “not found”.")
        body.append(f"<tr data-text='{html.escape((q['question_en'] + ' ' + q['question_hi'] + ' ' + q['product']).lower())}'>"
                    f"<td class='q'><div class='prod'>{html.escape(q['product'])} · {q['qid']}</div>"
                    f"<div>{html.escape(q['question_en'])}</div><div class='hi'>{html.escape(q['question_hi'])}</div>"
                    f"<div class='exp'><b>Expected:</b> {exp}</div></td>"
                    + "".join(cell_html(c) for c in row["cells"]) + "</tr>")
    counts = {}
    for key, group, label in GROUPS:
        vs = [r["cells"][[g[0] for g in GROUPS].index(key)] for r in rows]
        vs = [v for v in vs if v]
        if vs:
            counts[label] = sum(v["verdict"] in ("correct", "right to say not found") for v in vs), len(vs)
    summary = " · ".join(f"{k}: <b>{a}/{n}</b> right" for k, (a, n) in counts.items())
    page = f"""<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width'>
<title>Kaha Likha Hai? · results explorer</title><style>
body {{ font-family: 'Segoe UI', 'Nirmala UI', system-ui, sans-serif; margin: 0; background: #f6f4ee; color: #10231b; }}
header {{ background: #0b3d2e; color: #fff; padding: 22px 28px; }} header h1 {{ margin: 0 0 6px; font-size: 26px; }}
header p {{ margin: 4px 0; opacity: .9; }} input {{ font-size: 17px; padding: 8px 12px; width: 420px; margin-top: 10px; border-radius: 8px; border: 0; }}
table {{ border-collapse: collapse; width: 100%; }} td, th {{ vertical-align: top; padding: 10px; border-bottom: 1px solid #ddd8cc; }}
th {{ position: sticky; top: 0; background: #e9e5da; text-align: left; font-size: 14px; }}
td.q {{ width: 26%; font-size: 15px; }} .prod {{ font-size: 12px; color: #5b6b63; }} .hi {{ color: #0b3d2e; margin-top: 4px; }}
.exp {{ margin-top: 6px; font-size: 13px; }} td img {{ width: 100%; max-width: 330px; margin-top: 6px; border: 1px solid #ccc; }}
.verdict {{ font-size: 12px; font-weight: 700; text-transform: uppercase; }} .ok .verdict {{ color: #1a7f37; }}
.bad .verdict {{ color: #c0392b; }} .nf .verdict {{ color: #9a6700; }} .ans {{ font-weight: 600; margin: 3px 0; }}
.quote {{ font-size: 12px; color: #444; }} .pg {{ font-size: 12px; color: #5b6b63; }} .na {{ color: #999; }}
</style></head><body><header><h1>Kaha Likha Hai? · कहाँ लिखा है? · results explorer</h1>
<p>77 questions (English + Hindi) over 7 public health insurance policies (281 pages). Every answer below is BharatGen Patram 1.5
reading page images on a Kaggle GPU; on digital PDFs the quoted words are boxed on the page.</p>
<p>{summary}</p><p><a style='color:#ffd84d' href='https://github.com/webbsssss/kaha-likha-hai'>Code, evaluation and how to run it on your own policy</a></p>
<input id='f' placeholder='Filter: cataract, room, मोतियाबिंद, Star…' oninput="for (const tr of document.querySelectorAll('tbody tr')) tr.style.display = tr.dataset.text.includes(this.value.toLowerCase()) ? '' : 'none'">
</header><table><thead><tr><th>Question</th>{''.join(f'<th>{g[2]}</th>' for g in GROUPS)}</tr></thead>
<tbody>{''.join(body)}</tbody></table></body></html>"""
    (OUT / "index.html").write_text(page, encoding="utf-8")
    n_img = len(list((OUT / "img").glob("*.jpg")))
    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file()) / 1e6
    print(f"wrote {OUT.relative_to(ROOT)}/index.html with {n_img} page images ({size:.1f} MB); {summary}")
    if a.publish:
        from huggingface_hub import HfApi

        api = HfApi()
        repo = f"{api.whoami()['name']}/kaha-likha-hai-results"
        (OUT / "README.md").write_text("---\ntitle: Kaha Likha Hai results\nemoji: 📄\ncolorFrom: green\n"
                                       "colorTo: yellow\nsdk: static\npinned: false\nlicense: apache-2.0\n---\n",
                                       encoding="utf-8")
        api.create_repo(repo, repo_type="space", space_sdk="static", exist_ok=True)
        api.upload_folder(repo_id=repo, repo_type="space", folder_path=str(OUT), commit_message="results explorer")
        print(f"https://huggingface.co/spaces/{repo}")


if __name__ == "__main__":
    main()
