"""Test the live system (kaha/pipeline.py, used by app.py --live, ask.py and the notebook) on a Kaggle GPU.

    python scripts/kaggle_pipeline_test.py

Loads Patram 1.5, Param2-Embedding and both IndicTrans2 models from short-lived links, reads the first 12 pages of
the public Arogya Sanjeevani PDF and 3 phone photos, asks English, Hindi and unanswerable questions, and writes
pipeline_test.json (answers, timings, memory) to the notebook output.
"""
from __future__ import annotations

import base64
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kaggle_answer_launch import INDIC_EN, PARAM2  # noqa: E402
from kaggle_launch import BUILD, MODEL_ID, MODEL_REVISION, ROOT, kaggle, signed_weight_links, username  # noqa: E402

EN_INDIC = ("ai4bharat/indictrans2-en-indic-dist-200M", "2cfd0a20057756d756bf3e53528f492afc52f91a")
DATASET = "kaha-models-small"
PIP = ["torch==2.10.0", "torchvision", "transformers==4.57.6", "accelerate", "einops", "sentencepiece",
       "sacremoses", "IndicTransToolkit", "pypdfium2", "rapidocr-onnxruntime"]

BOOT = r'''
import base64, hashlib, json, os, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
START = time.time()
JOB = json.loads(base64.b64decode("__JOB__").decode())
def log(*a): print(f"[boot {time.time() - START:6.0f}s]", *a, flush=True)
inp = Path("/kaggle/input")
small = next(p for p in sorted(inp.rglob("en_indic_small")) if p.is_dir()).parent
for name in ("patram", "param2", "indic_en", "en_indic"):
    shutil.copytree(small / f"{name}_small", f"/tmp/models/{name}", dirs_exist_ok=True)
def fetch(f):
    import requests
    dst = Path("/tmp/models") / f["path"]; h, n = hashlib.sha256(), 0
    with requests.get(f["url"], stream=True, timeout=120) as r, open(dst, "wb") as out:
        if r.status_code != 200: raise RuntimeError(f"{f['path']}: HTTP {r.status_code}")
        for chunk in r.iter_content(1 << 23): out.write(chunk); h.update(chunk); n += len(chunk)
    if n != f["size"] or h.hexdigest() != f["sha256"]: raise RuntimeError(f"{f['path']}: checksum mismatch")
    return f["path"]
with ThreadPoolExecutor(4) as ex:
    for m in ex.map(fetch, JOB["files"]): log("ok", m)
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *JOB["pip"]], capture_output=True, text=True)
log("pip", r.returncode, (r.stdout + r.stderr)[-800:] if r.returncode else "")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.6"], capture_output=True)
pkg = Path("/tmp/app/kaha"); pkg.mkdir(parents=True, exist_ok=True)
for name, src in JOB["code"].items():
    (pkg / name).write_text(base64.b64decode(src).decode())
(Path("/tmp/app") / "test.py").write_text(base64.b64decode(JOB["test"]).decode())
log("exit", subprocess.run([sys.executable, "/tmp/app/test.py"], cwd="/tmp/app").returncode)
'''

TEST = r'''
import json, time, sys, glob, requests, torch
from pathlib import Path
sys.path.insert(0, "/tmp/app")
from PIL import Image
from kaha.pipeline import Pipeline
t0 = time.time()
pipe = Pipeline.load("/tmp/models/patram", "/tmp/models/param2", "/tmp/models/indic_en", "/tmp/models/en_indic")
out = {"load_s": round(time.time() - t0, 1),
       "gpu_gb": [round(torch.cuda.memory_allocated(i) / 2**30, 2) for i in range(torch.cuda.device_count())]}
print("loaded", out, flush=True)
url = "https://www.hdfcergo.com/docs/default-source/downloads/policy-wordings/health/arogya-sanjeevani-policy-retail-pw.pdf"
pdf = "/tmp/arogya.pdf"
open(pdf, "wb").write(requests.get(url, timeout=120, headers={"User-Agent": "Mozilla/5.0"}).content)
t0 = time.time()
pages = pipe.add_pdf(pdf, max_pages=12)
out["read_pdf_s"] = round(time.time() - t0, 1)
out["pages"] = len(pages)
out["card_p8"] = pages[7].card[:600]
print("read pdf", out["read_pdf_s"], flush=True)
qs = ["How much is covered for cataract surgery?",
      "मोतियाबिंद (cataract) के ऑपरेशन के लिए कितना कवर मिलता है?",
      "For how many days after discharge are expenses covered?",
      "What is the yearly premium for a 40-year-old with Rs 5 lakh cover?"]
out["pdf_answers"] = []
from kaha.highlight import highlight
for i, q in enumerate(qs):
    r = pipe.ask(q)
    r.pop("cited_image", None)
    if r["found"] and r.get("cited_page"):
        img, ok = highlight(pdf, int(r["cited_page"].split("#p")[1]), r.get("quote", ""))
        img.save(f"/kaggle/working/answer_{i}_page.png")
        r["quote_boxed"] = ok
    r["gpu_gb_after"] = [round(torch.cuda.max_memory_allocated(d) / 2**30, 2) for d in range(torch.cuda.device_count())]
    out["pdf_answers"].append(r)
    print(json.dumps(r, ensure_ascii=False)[:700], flush=True)
photos = sorted(glob.glob("/kaggle/input/**/photo/hdfc_arogya_sanjeevani_pw/p00[789].jpg", recursive=True))
if photos:
    t0 = time.time()
    pipe.add_images([Image.open(p).convert("RGB") for p in photos], "photos")
    out["read_photos_s"] = round(time.time() - t0, 1)
    r = pipe.ask("मोतियाबिंद के लिए कितना कवर है?")
    r.pop("cited_image", None)
    out["photo_answer"] = r
    print(json.dumps(r, ensure_ascii=False)[:600], flush=True)
Path("/kaggle/working/pipeline_test.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
print("PIPELINE TEST DONE", flush=True)
'''


def build_models_dataset(user: str) -> None:
    folder = BUILD / "kaggle_models_small"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    with zipfile.ZipFile(folder / "models_small.zip", "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, src in (("patram_small", "patram_small"), ("param2_small", "param2_small"),
                          ("indic_en_small", "indic_en_small"), ("en_indic_small", "en_indic_small")):
            for f in sorted((ROOT / "data" / src).rglob("*")):
                if f.is_file() and ".cache" not in f.parts:
                    zf.write(f, f"{name}/{f.relative_to(ROOT / 'data' / src).as_posix()}")
    ref = f"{user}/{DATASET}"
    (folder / "dataset-metadata.json").write_text(json.dumps({"title": DATASET, "id": ref,
                                                              "licenses": [{"name": "other"}]}), encoding="utf-8")
    exists = DATASET in kaggle("datasets", "list", "--mine", "--search", DATASET, check=False)
    print(kaggle("datasets", *(["version", "-m", "update"] if exists else ["create"]), "-p", str(folder))[-200:])
    for _ in range(60):
        if "ready" in kaggle("datasets", "status", ref, check=False).lower():
            return
        time.sleep(10)


def main() -> None:
    user = username()
    if "--skip-data" not in sys.argv:
        build_models_dataset(user)
    files = (signed_weight_links(MODEL_ID, MODEL_REVISION, prefix="patram/")
             + signed_weight_links(*PARAM2, prefix="param2/")
             + signed_weight_links(*INDIC_EN, prefix="indic_en/")
             + signed_weight_links(*EN_INDIC, prefix="en_indic/"))
    code = {n: (ROOT / "kaha" / n).read_text(encoding="utf-8") for n in
            ("__init__.py", "pipeline.py", "search.py", "highlight.py", "metrics.py")}
    job = {"files": files, "pip": PIP, "code": {k: base64.b64encode(v.encode()).decode() for k, v in code.items()},
           "test": base64.b64encode(TEST.encode()).decode()}
    name = "kaha-pipeline-test"
    folder = BUILD / "kernels" / name
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    (folder / "run.py").write_text(BOOT.replace("__JOB__", base64.b64encode(json.dumps(job).encode()).decode()),
                                   encoding="utf-8")
    meta = {"id": f"{user}/{name}", "title": name, "code_file": "run.py", "language": "python", "kernel_type": "script",
            "is_private": True, "enable_gpu": True, "enable_internet": True,
            "dataset_sources": [f"{user}/{DATASET}", f"{user}/kahaan-inputs"]  # Kaggle dataset made before the rename, "competition_sources": [],
            "kernel_sources": []}
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(kaggle("kernels", "push", "-p", str(folder), "--accelerator", "NvidiaTeslaT4", "-t", "3600", check=False)
          .strip()[-300:])


if __name__ == "__main__":
    main()
