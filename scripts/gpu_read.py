# /// script
# requires-python = ">=3.10"
# dependencies = ["torch==2.10.0", "torchvision", "transformers==4.57.6", "accelerate", "einops", "pillow"]
# ///
"""Read corpus pages with Patram 1.5 on one or more GPUs (Kaggle 2x T4, an HF Job, or any CUDA machine).

    python gpu_read.py --pages DIR --out DIR --model PATH_OR_ID --spec spec.json
    python gpu_read.py --pages DIR --out DIR --model PATH_OR_ID --smoke

DIR for --pages holds pages.jsonl plus the clean/ and photo/ image folders. A spec lists what to read:
    {"reads": [{"task": "card", "conditions": ["clean", "photo"], "pages": "all"},
               {"task": "markdown", "conditions": ["clean", "photo"], "pages": ["doc#p3", ...]}],
     "batch": {"card": 4, "markdown": 3}, "max_minutes": 600}

Each result is written as its own JSON file, <out>/reads/<task>/<condition>/<doc_id>/pNNN.json, so a stopped run
resumes where it left off. Pages with the same image size give inputs of the same length, so they are batched
without padding; on out-of-memory a batch is split in half and retried.

Calling convention follows BharatGen's examples/inference_hf.py for Patram 1.5: the chat template writes the
image placeholders, one user turn lists {"type": "image"} entries before the text, no system message, greedy
decoding.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from collections import defaultdict
from pathlib import Path

MODEL_ID = "bharatgenai/Patram1.5-7B"
MODEL_REVISION = "02bef1fe7f87ee19288aacca852a7314567e3d96"  # pinned: the model runs custom code

PROMPTS = {
    # Official parsing prompt from the model's examples.
    "markdown": "Parse this document to Markdown.",
    # OCR 3.0 style: ask only for what a search index and a reader need, in our own format.
    "card": (
        "This is one page of a health insurance policy. Read it and reply in exactly this format, in English.\n"
        "TOPICS: the benefits, exclusions, definitions, conditions or procedures on this page, each with its "
        "clause number if printed, separated by semicolons.\n"
        "FACTS: one line per limit, amount, percentage, period, age or condition printed on this page, copied "
        "exactly with its label, for example: 1.3 Cataract: 25% of Sum Insured or Rs.40,000, whichever is lower, "
        "per eye.\n"
        "UNCLEAR: any part of the page that is blurred, cut off or unreadable, or none."
    ),
}
MAX_NEW_TOKENS = {"markdown": 2048, "card": 1024}
SMOKE_PAGES = ["hdfc_arogya_sanjeevani_pw#p8", "hdfc_arogya_sanjeevani_pw#p9", "care_supreme_pw#p20",
               "tata_medicare_pw#p10"]

START = time.time()


def log(*a) -> None:
    print(f"[{time.time() - START:7.1f}s]", *a, flush=True)


def load_model(model_path: str):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    n_gpu = torch.cuda.device_count()
    major = torch.cuda.get_device_capability(0)[0] if n_gpu else 0
    dtype = torch.bfloat16 if major >= 8 else (torch.float16 if n_gpu else torch.float32)
    kw = {"trust_remote_code": True}
    if not os.path.isdir(model_path):
        kw.update(revision=MODEL_REVISION, token=os.environ.get("HF_TOKEN"))
    processor = AutoProcessor.from_pretrained(model_path, **kw)
    if n_gpu > 1:
        # Leave room on GPU 0 for the vision tower's activations; the decoder layers are spread over both cards.
        free = [torch.cuda.mem_get_info(i)[1] / 2**30 for i in range(n_gpu)]
        max_memory = {i: f"{max(1, int(free[i] - (6 if i == 0 else 4.5)))}GiB" for i in range(n_gpu)}
        device_map, extra = "auto", {"max_memory": max_memory}
    else:
        device_map, extra = ("cuda:0" if n_gpu else "cpu"), {}
    model = AutoModelForImageTextToText.from_pretrained(
        model_path, dtype=dtype, device_map=device_map, **extra, **kw
    ).eval()
    return model, processor, str(dtype).replace("torch.", "")


def chat_text(processor, prompt: str, n_images: int) -> str:
    content = [{"type": "image"} for _ in range(n_images)] + [{"type": "text", "text": prompt}]
    return processor.tokenizer.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                                   add_generation_prompt=True)


def generate(model, processor, prompt: str, images: list, max_new_tokens: int) -> list[dict]:
    """One batch: every image gets the same prompt. Returns one result per image."""
    import torch

    text = chat_text(processor, prompt, 1)
    inputs = processor(text=[text] * len(images), images=images, return_tensors="pt")
    lengths = inputs["attention_mask"].sum(dim=1).tolist()
    if len(set(lengths)) != 1:
        raise ValueError(f"batch inputs differ in length {lengths}; batch only same-size pages")
    inputs = inputs.to(model.get_input_embeddings().weight.device)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    seconds = time.perf_counter() - t0
    n_in = inputs["input_ids"].shape[1]
    new = out[:, n_in:]
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    pad = model.generation_config.pad_token_id
    results = []
    for i, text_out in enumerate(processor.post_process_image_text_to_text(new)):
        ids = [t for t in new[i].tolist() if t != pad]
        n_new = len(ids) - (1 if ids and ids[-1] in eos else 0)
        results.append({"text": text_out.strip(), "prompt_tokens": int(n_in), "new_tokens": int(n_new),
                        "hit_limit": not (ids and ids[-1] in eos), "batch_size": len(images),
                        "batch_seconds": round(seconds, 3), "seconds": round(seconds / len(images), 3)})
    return results


def run_batch(model, processor, task: str, items: list, pages_dir: Path, out_dir: Path, env: dict) -> int:
    """items: [(row, condition)]. Writes one file per read. Splits the batch on out-of-memory."""
    import torch
    from PIL import Image

    images = [Image.open(pages_dir / Path(row[f"{cond}_image"]).relative_to("data/pages")).convert("RGB")
              for row, cond in items]
    try:
        results = generate(model, processor, PROMPTS[task], images, MAX_NEW_TOKENS[task])
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        if len(items) == 1:
            log(f"OOM on single read {items[0][0]['page_id']} {items[0][1]} {task}; skipped")
            return 0
        half = len(items) // 2
        log(f"OOM at batch {len(items)}; splitting")
        return (run_batch(model, processor, task, items[:half], pages_dir, out_dir, env)
                + run_batch(model, processor, task, items[half:], pages_dir, out_dir, env))
    for (row, cond), res in zip(items, results):
        dst = out_dir / "reads" / task / cond / row["doc_id"] / f"p{row['page']:03d}.json"
        dst.parent.mkdir(parents=True, exist_ok=True)
        record = {"page_id": row["page_id"], "doc_id": row["doc_id"], "page": row["page"], "condition": cond,
                  "task": task, "prompt": PROMPTS[task], **res, "env": env}
        tmp = dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, dst)
    return len(items)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=MODEL_ID, help="hub id (pinned revision) or a local folder")
    ap.add_argument("--spec", help="JSON file describing the reads")
    ap.add_argument("--smoke", action="store_true", help="4 pages, both tasks and conditions, plus a batching check")
    a = ap.parse_args()

    import torch
    import transformers
    from PIL import Image

    pages_dir, out_dir = Path(a.pages), Path(a.out)
    rows = {r["page_id"]: r for r in map(json.loads, open(pages_dir / "pages.jsonl", encoding="utf-8"))}
    if a.smoke:
        spec = {"reads": [{"task": t, "conditions": ["clean", "photo"], "pages": SMOKE_PAGES}
                          for t in ("card", "markdown")], "batch": {"card": 4, "markdown": 2}, "max_minutes": 40}
    else:
        spec = json.loads(Path(a.spec).read_text(encoding="utf-8"))
    batch_size = spec.get("batch", {})
    max_minutes = float(spec.get("max_minutes", 0))
    MAX_NEW_TOKENS.update({k: int(v) for k, v in spec.get("max_new_tokens", {}).items()})

    gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    log(f"torch {torch.__version__}, transformers {transformers.__version__}, gpus {gpus}")
    model, processor, dtype = load_model(a.model)
    mem = [round(torch.cuda.memory_allocated(i) / 2**30, 2) for i in range(len(gpus))]
    log(f"model loaded as {dtype}; GiB per GPU {mem}")
    env = {"model": MODEL_ID, "revision": MODEL_REVISION, "dtype": dtype, "torch": torch.__version__,
           "transformers": transformers.__version__, "gpus": gpus, "python": platform.python_version()}
    (out_dir / "env.json").parent.mkdir(parents=True, exist_ok=True)
    (out_dir / "env.json").write_text(json.dumps(env, indent=2), encoding="utf-8")

    done = 0
    stats = defaultdict(lambda: [0, 0.0, 0])  # (task, condition) -> [reads, seconds, new tokens]
    for read in spec["reads"]:
        task = read["task"]
        ids = list(rows) if read["pages"] == "all" else read["pages"]
        for cond in read["conditions"]:
            todo = []
            for pid in ids:
                row = rows[pid]
                dst = out_dir / "reads" / task / cond / row["doc_id"] / f"p{row['page']:03d}.json"
                if not dst.exists():
                    todo.append(row)
            groups = defaultdict(list)
            for row in todo:
                with Image.open(pages_dir / Path(row[f"{cond}_image"]).relative_to("data/pages")) as im:
                    groups[im.size].append(row)
            log(f"{task}/{cond}: {len(todo)} to read in {len(groups)} size groups")
            for size, group in sorted(groups.items(), key=lambda kv: -len(kv[1])):
                bs = int(batch_size.get(task, 1))
                for i in range(0, len(group), bs):
                    if max_minutes and time.time() - START > max_minutes * 60:
                        log("time limit reached; stopping cleanly")
                        return 0
                    items = [(row, cond) for row in group[i:i + bs]]
                    t0 = time.time()
                    n = run_batch(model, processor, task, items, pages_dir, out_dir, env)
                    done += n
                    s = stats[(task, cond)]
                    s[0] += n
                    s[1] += time.time() - t0
                    for row, _ in items:
                        f = out_dir / "reads" / task / cond / row["doc_id"] / f"p{row['page']:03d}.json"
                        if f.exists():
                            rec = json.loads(f.read_text(encoding="utf-8"))
                            s[2] += rec["new_tokens"]
                            if a.smoke:
                                print("-" * 70, f"\n{rec['page_id']} {cond} {task} | {rec['new_tokens']} tokens, "
                                      f"{rec['seconds']}s/read in batch {rec['batch_size']}, "
                                      f"limit hit: {rec['hit_limit']}\n{rec['text'][:2500]}", flush=True)
                    if done <= 8 or done % 20 < len(items):
                        log(f"{done} reads done; last batch {len(items)} x {task}/{cond} {size}: {time.time() - t0:.1f}s")

    if a.smoke:  # does batching change the reply? Re-read one page alone and compare with its batched read.
        row = rows[SMOKE_PAGES[0]]
        image = Image.open(pages_dir / Path(row["clean_image"]).relative_to("data/pages")).convert("RGB")
        single = generate(model, processor, PROMPTS["card"], [image], MAX_NEW_TOKENS["card"])[0]
        batched = json.loads((out_dir / "reads" / "card" / "clean" / row["doc_id"] /
                              f"p{row['page']:03d}.json").read_text(encoding="utf-8"))
        same = single["text"] == batched["text"]
        log(f"batching check on {row['page_id']}: identical={same}; single {single['seconds']}s, "
            f"batched {batched['seconds']}s/read (batch {batched['batch_size']})")
        (out_dir / "batching_check.json").write_text(json.dumps({"page_id": row["page_id"], "identical": same,
                                                                 "single": single, "batched": batched},
                                                                ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {f"{t}/{c}": {"reads": n, "seconds_per_read": round(sec / max(n, 1), 2),
                            "new_tokens_per_read": round(tok / max(n, 1), 1)} for (t, c), (n, sec, tok) in stats.items()}
    log("summary", json.dumps(summary))
    (out_dir / f"summary_{int(START)}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
