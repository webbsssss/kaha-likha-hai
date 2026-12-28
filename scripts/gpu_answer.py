"""GPU job: translation, Param2 embeddings, hybrid search, and Patram 1.5 answers (Kaggle 2x T4 or any GPU).

    python gpu_answer.py --data DIR --cards DIR --out DIR --patram DIR --param2 DIR --indic-en DIR [--limit N]

Stages (each result file is written once, so a restarted job skips finished work):
  1. IndicTrans2 (indic->en) translates the Hindi questions to English.            -> translations.json
  2. Param2-Embedding-1.4B embeds every page for each reader, and every query.     -> embeddings.npz
  3. Hybrid search (BM25 + Param2, reciprocal rank fusion) per reader.             -> rankings.json
  4. Patram 1.5 answers from the top pages, citing the page, or replies NOT_FOUND. -> answers.jsonl
     Pipelines:  P1 Patram reads the page images (ours)
                 P2 RapidOCR text of the same kind of input, answered by Patram as a text model
                 P3 the PDF text layer, answered by Patram as a text model (clean PDFs only)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

START = time.time()
K_ANSWER = 3
INSTRUCTION = "Retrieve text based on user query."
ONLY_CONDITIONS: set[str] = set()       # e.g. {"real"}: embed and rank only these conditions


def log(*a):
    print(f"[{time.time() - START:7.1f}s]", *a, flush=True)


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in open(p, encoding="utf-8")]


# ----------------------------------------------------------------------------- inputs
def load_inputs(data: Path, card_dirs: list[Path]):
    corpus = read_jsonl(next(data.rglob("corpus_pages.jsonl")))
    mmlb = read_jsonl(next(data.rglob("mmlb_pages.jsonl")))
    qs = read_jsonl(next(data.rglob("questions.jsonl")))
    mq = read_jsonl(next(data.rglob("mmlb_questions.jsonl")))
    texts = {("text_layer", "clean"): {p["page_id"]: p["text_layer"] for p in corpus}}
    for cond in ("clean", "photo"):
        f = next(data.rglob(f"rapidocr_{cond}.jsonl"))
        texts[("rapidocr", cond)] = {r["page_id"]: r["text"] for r in read_jsonl(f)}
        texts[("patram_card", cond)] = {}
        for d in card_dirs:
            for f in d.rglob(f"reads/card/{cond}/*/p*.json"):
                r = json.loads(f.read_text(encoding="utf-8"))
                texts[("patram_card", cond)].setdefault(r["page_id"], r["text"])
    texts[("text_layer", "mmlb")] = {p["page_id"]: p["text_layer"] for p in mmlb}
    # Optional: real phone photos of a printed policy (scripts/real_photos_prepare.py), matched to their pages.
    real = next(iter(sorted(data.rglob("real_pages.jsonl"))), None)
    if real:
        by_id = {p["page_id"]: p for p in corpus}
        texts[("rapidocr", "real")] = {}
        for r in read_jsonl(real):
            if r["page_id"] in by_id:
                by_id[r["page_id"]]["real_image"] = str(real.parent / r["image"])
                texts[("rapidocr", "real")][r["page_id"]] = r["ocr"]
        texts[("patram_card", "real")] = {}
        for d in card_dirs:
            for f in d.rglob("reads/card/real/*/p*.json"):
                rec = json.loads(f.read_text(encoding="utf-8"))
                texts[("patram_card", "real")].setdefault(rec["page_id"], rec["text"])
    if ONLY_CONDITIONS:
        texts = {k: v for k, v in texts.items() if k[1] in ONLY_CONDITIONS}
    for k, v in texts.items():
        log(f"reader {k}: {len(v)} pages")
    return corpus, mmlb, qs, mq, texts


# ----------------------------------------------------------------------------- stage 1
def translate(qs, out: Path, model_dir: str, field: str = "question_hi", name: str = "translations.json") -> dict:
    dst = out / name
    if dst.exists():
        return json.loads(dst.read_text(encoding="utf-8"))
    import torch
    from IndicTransToolkit.processor import IndicProcessor
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_dir, trust_remote_code=True,
                                                  dtype=torch.float16).to("cuda:0").eval()
    ip = IndicProcessor(inference=True)
    qs = [q for q in qs if q.get(field)]
    src = [q[field] for q in qs]
    res = []
    for i in range(0, len(src), 16):
        batch = ip.preprocess_batch(src[i:i + 16], src_lang="hin_Deva", tgt_lang="eng_Latn")
        enc = tok(batch, truncation=True, padding="longest", return_tensors="pt").to("cuda:0")
        with torch.inference_mode():
            gen = model.generate(**enc, use_cache=False, min_length=0, max_length=256, num_beams=5)
        dec = tok.batch_decode(gen, skip_special_tokens=True, clean_up_tokenization_spaces=True)
        res += ip.postprocess_batch(dec, lang="eng_Latn")
    out_map = {q["qid"]: t for q, t in zip(qs, res)}
    dst.write_text(json.dumps(out_map, ensure_ascii=False, indent=1), encoding="utf-8")
    del model
    torch.cuda.empty_cache()
    log(f"translated {len(out_map)} questions; e.g. {list(out_map.items())[:2]}")
    return out_map


# ----------------------------------------------------------------------------- stage 2
def embed(texts, queries: dict[str, str], out: Path, model_dir: str):
    import numpy as np

    dst = out / "embeddings.npz"
    if dst.exists():
        z = np.load(dst, allow_pickle=True)
        return z["page_ids"].item(), z["page_vecs"].item(), z["query_ids"].tolist(), z["query_vecs"]
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_dir, trust_remote_code=True, dtype=torch.float16).to("cuda:0").eval()

    def enc(batch_texts, query):
        vecs = []
        for i in range(0, len(batch_texts), 16):
            b = [t if t.strip() else " " for t in batch_texts[i:i + 16]]
            kw = {"max_length": 1024 if not query else 128, "dimensions": 1024}
            if query:
                kw["instruction"] = INSTRUCTION
            with torch.inference_mode():
                v = model.encode(b, tok, **kw)
            vecs.append(np.asarray(v.float().cpu() if hasattr(v, "cpu") else v, dtype=np.float32))
        return np.concatenate(vecs)

    page_ids, page_vecs = {}, {}
    for (reader, cond), d in texts.items():
        if not d:
            continue
        ids = sorted(d)
        page_ids[f"{reader}|{cond}"] = ids
        page_vecs[f"{reader}|{cond}"] = enc([d[i] for i in ids], query=False).astype(np.float16)
        log(f"embedded {len(ids)} pages for {reader}|{cond}")
    qids = sorted(queries)
    qvecs = enc([queries[q] for q in qids], query=True).astype(np.float16)
    np.savez(dst, page_ids=np.array(page_ids, dtype=object), page_vecs=np.array(page_vecs, dtype=object),
             query_ids=np.array(qids, dtype=object), query_vecs=qvecs)
    model = None  # noqa: F841  (free GPU memory before Patram loads)
    torch.cuda.empty_cache()
    log(f"embedded {len(qids)} queries")
    return page_ids, page_vecs, qids, qvecs


# ----------------------------------------------------------------------------- stage 3
def rankings(texts, qs, mq, translations, emb, search_mod, out: Path) -> dict:
    import numpy as np

    dst = out / "rankings.json"
    if dst.exists():
        return json.loads(dst.read_text(encoding="utf-8"))
    page_ids, page_vecs, qids, qvecs = emb
    qindex = {q: i for i, q in enumerate(qids)}
    res = {}
    for (reader, cond), d in texts.items():
        if not d:
            continue
        key = f"{reader}|{cond}"
        bm = search_mod.BM25(d)
        ids = page_ids.get(key) or sorted(d)
        P = page_vecs[key].astype(np.float32) if key in page_vecs else None
        items = mq if cond == "mmlb" else qs
        for q in items:
            docs = [q["doc_id"]] if cond == "mmlb" else q["docs"]
            allowed = {i for i in ids if i.split("#")[0] in docs}
            variants = {"en": q.get("question_en", q.get("question"))}
            if cond != "mmlb":
                variants["hi"] = q["question_hi"]
                variants["hi2en"] = translations.get(q["qid"], "")
            for lang, text in variants.items():
                for mode in (("my_policy",) if cond == "mmlb" else ("my_policy", "library")):
                    qtext = text if mode == "my_policy" else f"{q['product']} {text}"
                    allow = allowed if mode == "my_policy" else None
                    # A Hindi question in Devanagari gives BM25 nothing to match; leave it to Param2.
                    has_terms = bool(search_mod.tokenize(text))
                    bm_rank = bm.rank(qtext, allow)[:50] if has_terms else []
                    qkey = f"{q['qid']}|{lang}|{mode}"
                    if qkey in qindex and P is not None:
                        s = P @ qvecs[qindex[qkey]].astype(np.float32)
                        order = [ids[j] for j in np.argsort(-s) if allow is None or ids[j] in allow][:50]
                    else:
                        order = []
                    hyb = search_mod.rrf([r for r in (bm_rank, order) if r])[:50]
                    res[f"{key}|{qkey}"] = {"bm25": bm_rank[:10], "dense": order[:10], "hybrid": hyb[:10]}
    # Fused index: BM25 over Patram's card + the page's OCR (photo) or text layer (clean), Param2 on the same text.
    for cond, base in (("photo", "rapidocr"), ("clean", "text_layer"), ("real", "rapidocr")):
        cards = texts.get(("patram_card", cond), {})
        base_t = texts.get((base, cond), {})
        bkey = f"{base}|{cond}"
        if not cards or bkey not in page_ids:
            continue
        joined = {i: cards.get(i, "") + "\n" + base_t.get(i, "") for i in base_t}
        bm = search_mod.BM25(joined)
        ids = page_ids[bkey]
        P = page_vecs[bkey].astype(np.float32)
        for q in qs:
            allowed = {i for i in ids if i.split("#")[0] in q["docs"]}
            for lang, text in (("en", q["question_en"]), ("hi", q["question_hi"]),
                               ("hi2en", translations.get(q["qid"], ""))):
                qkey = f"{q['qid']}|{lang}|my_policy"
                if not text or qkey not in qindex:
                    continue
                bm_rank = bm.rank(text, allowed)[:50] if search_mod.tokenize(text) else []
                s = P @ qvecs[qindex[qkey]].astype(np.float32)
                order = [ids[j] for j in np.argsort(-s) if ids[j] in allowed][:50]
                hyb = search_mod.rrf([r for r in (bm_rank, order) if r])[:50]
                res[f"fused|{cond}|{qkey}"] = {"bm25": bm_rank[:10], "dense": order[:10], "hybrid": hyb[:10]}
    dst.write_text(json.dumps(res), encoding="utf-8")
    log(f"wrote {len(res)} rankings")
    return res


# ----------------------------------------------------------------------------- stage 4
IMG_PROMPT = (
    "You are reading {n} pages of {what}, shown as Image 1 to Image {n}.\n"
    "Question: {question}\n"
    "Answer only from these pages. Reply with JSON only, in this form:\n"
    '{{"answer": "short answer with the exact limit, amount or period as printed", "image": 1, '
    '"quote": "the exact words on that page that support the answer"}}\n'
    'If these pages do not state the answer, reply exactly: {{"answer": "NOT_FOUND"}}'
)
TXT_PROMPT = (
    "Below are {n} pages of {what}, as text read from the pages.\n\n{pages}\n\n"
    "Question: {question}\n"
    "Answer only from these pages. Reply with JSON only, in this form:\n"
    '{{"answer": "short answer with the exact limit, amount or period as printed", "page": 1, '
    '"quote": "the exact words on that page that support the answer"}}\n'
    'If these pages do not state the answer, reply exactly: {{"answer": "NOT_FOUND"}}'
)


def answer_jobs(qs, mq, translations, ranks):
    """(job_id, pipeline, condition, question text, what, ranking key, page reader for text pipelines)."""
    jobs = []
    for q in qs:
        what = f"the health insurance policy \"{q['product']}\""
        for cond in ("clean", "photo"):
            jobs.append((f"{q['qid']}|P1|{cond}|en", "P1", cond, q["question_en"], what,
                         f"patram_card|{cond}|{q['qid']}|en|my_policy", None))
            jobs.append((f"{q['qid']}|P2|{cond}|en", "P2", cond, q["question_en"], what,
                         f"rapidocr|{cond}|{q['qid']}|en|my_policy", ("rapidocr", cond)))
        jobs.append((f"{q['qid']}|P3|clean|en", "P3", "clean", q["question_en"], what,
                     f"text_layer|clean|{q['qid']}|en|my_policy", ("text_layer", "clean")))
        if translations.get(q["qid"]):
            jobs.append((f"{q['qid']}|P1|photo|hi2en", "P1", "photo", translations[q["qid"]], what,
                         f"patram_card|photo|{q['qid']}|hi2en|my_policy", None))
        # Same pages for both readers (fused search), so only the way of reading differs.
        jobs.append((f"{q['qid']}|F1|photo|en", "P1", "photo", q["question_en"], what,
                     f"fused|photo|{q['qid']}|en|my_policy", None))
        jobs.append((f"{q['qid']}|F2|photo|en", "P2", "photo", q["question_en"], what,
                     f"fused|photo|{q['qid']}|en|my_policy", ("rapidocr", "photo")))
        if translations.get(q["qid"]):
            jobs.append((f"{q['qid']}|F1|photo|hi2en", "P1", "photo", translations[q["qid"]], what,
                         f"fused|photo|{q['qid']}|hi2en|my_policy", None))
        # Real phone photos (only for documents that were photographed): same three jobs.
        jobs.append((f"{q['qid']}|F1|real|en", "P1", "real", q["question_en"], what,
                     f"fused|real|{q['qid']}|en|my_policy", None))
        jobs.append((f"{q['qid']}|F2|real|en", "P2", "real", q["question_en"], what,
                     f"fused|real|{q['qid']}|en|my_policy", ("rapidocr", "real")))
        if translations.get(q["qid"]):
            jobs.append((f"{q['qid']}|F1|real|hi2en", "P1", "real", translations[q["qid"]], what,
                         f"fused|real|{q['qid']}|hi2en|my_policy", None))
    for q in mq:
        what = "a document"
        jobs.append((f"{q['qid']}|P1|mmlb|en", "P1", "mmlb", q["question"], what,
                     f"text_layer|mmlb|{q['qid']}|en|my_policy", None))
        jobs.append((f"{q['qid']}|P3|mmlb|en", "P3", "mmlb", q["question"], what,
                     f"text_layer|mmlb|{q['qid']}|en|my_policy", ("text_layer", "mmlb")))
    return [j for j in jobs if j[5] in ranks and ranks[j[5]]["hybrid"]]


def run_answers(jobs, ranks, texts, corpus, mmlb, data: Path, out: Path, patram_dir: str, max_minutes: float):
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    dst = out / "answers.jsonl"
    done = {json.loads(line)["job"] for line in open(dst, encoding="utf-8")} if dst.exists() else set()
    todo = [j for j in jobs if j[0] not in done]
    log(f"answers: {len(todo)} to do, {len(done)} already done")
    if not todo:
        return
    n_gpu = torch.cuda.device_count()
    major = torch.cuda.get_device_capability(0)[0]
    dtype = torch.bfloat16 if major >= 8 else torch.float16
    proc = AutoProcessor.from_pretrained(patram_dir, trust_remote_code=True)
    extra = {}
    if n_gpu > 1:
        tot = [torch.cuda.mem_get_info(i)[1] / 2**30 for i in range(n_gpu)]
        extra["max_memory"] = {i: f"{int(tot[i] - (6 if i == 0 else 4.5))}GiB" for i in range(n_gpu)}
    model = AutoModelForImageTextToText.from_pretrained(patram_dir, trust_remote_code=True, dtype=dtype,
                                                        device_map="auto", **extra).eval()
    dev = model.get_input_embeddings().weight.device
    images = {}
    for p in corpus:
        images[("clean", p["page_id"])] = data / p["clean_image"]
        images[("photo", p["page_id"])] = data / p["photo_image"]
        if p.get("real_image"):
            images[("real", p["page_id"])] = Path(p["real_image"])
    for p in mmlb:
        images[("mmlb", p["page_id"])] = data / p["clean_image"]
    env = {"dtype": str(dtype), "gpus": [torch.cuda.get_device_name(i) for i in range(n_gpu)],
           "torch": torch.__version__}
    with open(dst, "a", encoding="utf-8") as f:
        for n, (jid, pipe, cond, question, what, rkey, reader) in enumerate(todo):
            if max_minutes and time.time() - START > max_minutes * 60:
                log("time limit reached; stopping cleanly")
                break
            top_all = ranks[rkey]["hybrid"][:K_ANSWER]
            reply, err, k_used, seconds, n_in = "", "oom", 0, 0.0, 0
            for k in range(len(top_all), 0, -1):   # on out-of-memory, retry with fewer pages
                top = top_all[:k]
                if pipe == "P1":
                    imgs = [Image.open(images[(cond, pid)]).convert("RGB") for pid in top]
                    prompt = IMG_PROMPT.format(n=len(top), what=what, question=question)
                    content = [{"type": "image"} for _ in imgs] + [{"type": "text", "text": prompt}]
                else:
                    pages_txt = "\n\n".join(
                        f"[Page {i + 1}]\n{' '.join(texts[reader].get(pid, '').split()[:1100])}"
                        for i, pid in enumerate(top))
                    prompt = TXT_PROMPT.format(n=len(top), what=what, pages=pages_txt, question=question)
                    imgs, content = [], [{"type": "text", "text": prompt}]
                text = proc.tokenizer.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                                          add_generation_prompt=True)
                kw = {"images": imgs} if imgs else {}
                inputs = proc(text=text, return_tensors="pt", **kw).to(dev)
                n_in = int(inputs["input_ids"].shape[1])
                t0 = time.perf_counter()
                try:
                    with torch.inference_mode():
                        gen = model.generate(**inputs, max_new_tokens=200, do_sample=False)
                    reply = proc.post_process_image_text_to_text(gen[:, n_in:])[0].strip()
                    err, k_used, seconds = None, k, time.perf_counter() - t0
                    break
                except torch.cuda.OutOfMemoryError:
                    del inputs
                    torch.cuda.empty_cache()
                    log(f"OOM on {jid} with {k} pages; retrying with fewer")
            rec = {"job": jid, "pipeline": pipe, "condition": cond, "question": question, "top_pages": top_all[:k_used],
                   "reply": reply, "error": err, "seconds": round(seconds, 2), "prompt_tokens": n_in, "env": env}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if n < 5 or n % 25 == 0:
                log(f"{n + 1}/{len(todo)} {jid}: {rec['seconds']}s, {rec['prompt_tokens']} in -> {reply[:160]!r}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--cards", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--patram", required=True)
    ap.add_argument("--param2", required=True)
    ap.add_argument("--indic-en", required=True)
    ap.add_argument("--search-module", required=True, help="path to kaha/search.py")
    ap.add_argument("--max-minutes", type=float, default=0)
    ap.add_argument("--skip", default="", help="comma list of stages to skip: translate,answers")
    ap.add_argument("--pipelines", default="", help="comma list of answer pipelines to run (P1,P2,P3); default all")
    ap.add_argument("--conditions", default="", help="comma list of conditions to answer (clean,photo,mmlb)")
    ap.add_argument("--fill-cards", default="", help="read missing Patram cards first, for these conditions")
    ap.add_argument("--fill-minutes", type=float, default=90, help="time budget for reading missing cards")
    ap.add_argument("--job-regex", default="", help="only answer jobs whose id matches, e.g. '\\|mmlb\\||\\|P2\\|'")
    ap.add_argument("--reader", default="/tmp/gpu_read.py", help="path to scripts/gpu_read.py (for --fill-cards)")
    ap.add_argument("--only-conditions", default="", help="embed and rank only these conditions, e.g. real")
    a = ap.parse_args()
    ONLY_CONDITIONS.update(filter(None, a.only_conditions.split(",")))
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    import importlib.util

    spec = importlib.util.spec_from_file_location("search", a.search_module)
    search_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(search_mod)

    card_dirs = [Path(d) for d in a.cards.split(",") if d] + [out]
    corpus, mmlb, qs, mq, texts = load_inputs(data, card_dirs)
    if a.fill_cards:  # stage 0: Patram cards for pages the card run did not reach (same reader, same prompt)
        import shutil
        import subprocess

        for cond in a.fill_cards.split(","):
            if cond == "real":
                # gpu_read.py reads <pages>/pages.jsonl and images under <pages>/<cond>/...; build that for the photos.
                tmp = Path("/tmp/real_pages")
                rows = []
                for p in corpus:
                    if p.get("real_image") and p["page_id"] not in texts.get(("patram_card", "real"), {}):
                        dst = tmp / "real" / p["doc_id"] / f"p{p['page']:03d}.jpg"
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy(p["real_image"], dst)
                        rows.append({**p, "real_image": f"data/pages/real/{p['doc_id']}/p{p['page']:03d}.jpg"})
                if not rows:
                    continue
                with open(tmp / "pages.jsonl", "w", encoding="utf-8") as fh:
                    for r in rows:
                        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                pages_arg, ids = tmp, [r["page_id"] for r in rows]
            else:
                pages_arg = data / "data" / "pages"
                ids = [p["page_id"] for p in corpus if p["page_id"] not in texts.get(("patram_card", cond), {})]
            if not ids:
                continue
            spec = out / f"fill_spec_{cond}.json"
            spec.write_text(json.dumps({"reads": [{"task": "card", "conditions": [cond], "pages": ids}],
                                        "batch": {"card": 4}, "max_minutes": a.fill_minutes,
                                        "max_new_tokens": {"card": 512}}), encoding="utf-8")
            log(f"stage 0: reading {len(ids)} missing {cond} cards")
            subprocess.run([sys.executable, a.reader, "--pages", str(pages_arg), "--out", str(out),
                            "--model", a.patram, "--spec", str(spec)], check=False)
        corpus, mmlb, qs, mq, texts = load_inputs(data, card_dirs)
    skip = set(filter(None, a.skip.split(",")))
    translations = {}
    if "translate" not in skip:
        try:
            translations = translate(qs, out, a.indic_en)
        except Exception as e:  # keep going without translations; Param2 still handles Hindi directly
            log(f"translation failed: {type(e).__name__}: {e}")
    queries = {}
    for q in qs:
        for lang, text in (("en", q["question_en"]), ("hi", q["question_hi"]), ("hi2en", translations.get(q["qid"]))):
            if text:
                queries[f"{q['qid']}|{lang}|my_policy"] = text
                queries[f"{q['qid']}|{lang}|library"] = f"{q['product']} {text}"
    for q in mq:
        queries[f"{q['qid']}|en|my_policy"] = q["question"]
    emb = embed(texts, queries, out, a.param2)
    ranks = rankings(texts, qs, mq, translations, emb, search_mod, out)
    if "answers" not in skip:
        jobs = answer_jobs(qs, mq, translations, ranks)
        if a.pipelines:
            keep = set(a.pipelines.split(","))
            jobs = [j for j in jobs if j[1] in keep]
        if a.conditions:
            keep_c = set(a.conditions.split(","))
            jobs = [j for j in jobs if j[2] in keep_c]
        if a.job_regex:
            rx = re.compile(a.job_regex)
            jobs = [j for j in jobs if rx.search(j[0])]
        jobs.sort(key=lambda j: j[0].split("|")[3] != "en")   # English first: the core comparison finishes first
        log(f"{len(jobs)} answer jobs selected")
        run_answers(jobs, ranks, texts, corpus, mmlb, data, out, a.patram, a.max_minutes)
    log("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
