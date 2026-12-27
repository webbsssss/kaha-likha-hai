# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "torch==2.10.0",
#   "torchvision",
#   "transformers==4.57.6",
#   "accelerate",
#   "einops",
#   "pillow",
#   "huggingface_hub",
# ]
# ///
"""Read corpus pages with Patram 1.5 on a GPU. Self-contained, so it runs as an HF Job or in a Kaggle notebook.

    python gpu_read.py --pages /pages --out /out [--tasks card,markdown] [--conditions clean,photo]
                       [--shard 0 --num-shards 1] [--smoke]

--pages points at a folder holding pages.jsonl plus the clean/ and photo/ image folders
(data/pages/ in the repository, with data/pages.jsonl copied next to them).
Each result is written as its own JSON file:
    <out>/reads/<task>/<condition>/<doc_id>/pNNN.json
so a stopped run resumes where it left off, and shards never write to the same file.

Calling convention follows BharatGen's official example for Patram 1.5: the chat template writes the image
placeholders, the user turn lists {"type": "image"} entries before the text, no system message, greedy decoding.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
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
MAX_NEW_TOKENS = {"markdown": 2048, "card": 768}


def log(*a) -> None:
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def load_model(model_path: str):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    major = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 0
    dtype = torch.bfloat16 if major >= 8 else (torch.float16 if torch.cuda.is_available() else torch.float32)
    kw = {"trust_remote_code": True}
    if not os.path.isdir(model_path):
        kw.update(revision=MODEL_REVISION, token=os.environ.get("HF_TOKEN"))
    processor = AutoProcessor.from_pretrained(model_path, **kw)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path, dtype=dtype, device_map="auto" if torch.cuda.is_available() else "cpu", **kw
    ).eval()
    return model, processor, str(dtype).replace("torch.", "")


def ask(model, processor, prompt: str, images: list, max_new_tokens: int) -> dict:
    import torch

    messages = [{"role": "user", "content": [{"type": "image"} for _ in images] + [{"type": "text", "text": prompt}]}]
    text = processor.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=text, images=images, return_tensors="pt").to(model.device)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    seconds = time.perf_counter() - t0
    new = out[:, inputs["input_ids"].shape[1]:]
    reply = processor.post_process_image_text_to_text(new)[0].strip()
    return {"text": reply, "seconds": round(seconds, 3), "prompt_tokens": int(inputs["input_ids"].shape[1]),
            "new_tokens": int(new.shape[1]), "hit_limit": int(new.shape[1]) >= max_new_tokens}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", default="/pages")
    ap.add_argument("--out", default="/out")
    ap.add_argument("--model", default=MODEL_ID, help="hub id (pinned revision) or a local folder")
    ap.add_argument("--tasks", default="card,markdown")
    ap.add_argument("--conditions", default="clean,photo")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--smoke", action="store_true", help="read 3 pages per condition and print the replies")
    ap.add_argument("--max-minutes", type=float, default=0, help="stop cleanly after this long (0 = no limit)")
    a = ap.parse_args()

    import torch
    from PIL import Image

    start = time.time()
    pages_dir, out_dir = Path(a.pages), Path(a.out)
    rows = [json.loads(line) for line in open(pages_dir / "pages.jsonl", encoding="utf-8")]
    if a.smoke:
        picks = {"hdfc_arogya_sanjeevani_pw#p8", "care_supreme_pw#p20", "tata_medicare_pw#p10"}
        rows = [r for r in rows if r["page_id"] in picks]
    rows = [r for i, r in enumerate(rows) if i % a.num_shards == a.shard]
    tasks, conditions = a.tasks.split(","), a.conditions.split(",")
    jobs = [(r, c, t) for r in rows for c in conditions for t in tasks]
    log(f"shard {a.shard}/{a.num_shards}: {len(rows)} pages, {len(jobs)} reads; torch {torch.__version__}, "
        f"cuda {torch.cuda.is_available()}, gpus {[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}")

    model, processor, dtype = load_model(a.model)
    log(f"model loaded in {time.time() - start:.0f}s as {dtype}")
    env = {"model": MODEL_ID, "revision": MODEL_REVISION, "dtype": dtype, "torch": torch.__version__,
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
           "python": platform.python_version()}
    import transformers
    env["transformers"] = transformers.__version__

    done = skipped = 0
    for row, condition, task in jobs:
        if a.max_minutes and time.time() - start > a.max_minutes * 60:
            log("time limit reached; stopping cleanly")
            break
        dst = out_dir / "reads" / task / condition / row["doc_id"] / f"p{row['page']:03d}.json"
        if dst.exists():
            skipped += 1
            continue
        image = Image.open(pages_dir / Path(row[f"{condition}_image"]).relative_to("data/pages")).convert("RGB")
        try:
            result = ask(model, processor, PROMPTS[task], [image], MAX_NEW_TOKENS[task])
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            log(f"OOM on {row['page_id']} {condition} {task}; skipped")
            continue
        record = {"page_id": row["page_id"], "doc_id": row["doc_id"], "page": row["page"], "condition": condition,
                  "task": task, "prompt": PROMPTS[task], **result, "env": env}
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, dst)
        done += 1
        if a.smoke or done <= 3 or done % 25 == 0:
            log(f"{done} done | {row['page_id']} {condition} {task}: {result['seconds']}s, "
                f"{result['prompt_tokens']} in, {result['new_tokens']} out")
        if a.smoke:
            print("-" * 80 + "\n" + result["text"][:3000] + "\n" + "-" * 80, flush=True)
    log(f"finished: {done} new reads, {skipped} already there, {time.time() - start:.0f}s total")
    return 0


if __name__ == "__main__":
    sys.exit(main())
