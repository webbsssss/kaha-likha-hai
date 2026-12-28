"""Launch the answering job (scripts/gpu_answer.py) in private Kaggle notebooks (GPU T4 x2).

    python scripts/kaggle_answer_launch.py --name kaha-answer-img --pipelines P1
    python scripts/kaggle_answer_launch.py --name kaha-answer-txt --pipelines P2,P2s,P3

Inputs attached to the notebook:
  <user>/kaha-inputs       page images (from scripts/kaggle_launch.py)
  <user>/kaha-extra        questions, OCR reads, benchmark pages, small model files (built here)
  <user>/kaha-read-cards   output of the card run (Patram's page cards)
Weights come through short-lived links made with your local Hugging Face login.
"""
from __future__ import annotations

import argparse
import base64
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kaggle_launch import BUILD, MODEL_ID, MODEL_REVISION, ROOT, kaggle, signed_weight_links, username  # noqa: E402

EXTRA = "kaha-extra"
PARAM2 = ("bharatgenai/Param2-Embedding-1.4B", "96ba7c9b464f438c46392ec3b8e7c2610d0a18f9")
INDIC_EN = ("ai4bharat/indictrans2-indic-en-dist-200M", "d66a2122ad6d28184f3dc3797b652bd80ae3f65f")
PIP = ["torch==2.10.0", "torchvision", "transformers==4.57.6", "accelerate", "einops", "sentencepiece",
       "sacremoses", "IndicTransToolkit"]


def build_extra(user: str) -> None:
    folder = BUILD / "kaggle_extra"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    z = folder / "extra.zip"
    with zipfile.ZipFile(z, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(ROOT / "data" / "pages.jsonl", "inputs/corpus_pages.jsonl")
        zf.write(ROOT / "data" / "mmlb" / "pages.jsonl", "inputs/mmlb_pages.jsonl")
        zf.write(ROOT / "data" / "questions" / "questions.jsonl", "inputs/questions.jsonl")
        zf.write(ROOT / "data" / "mmlb" / "questions.jsonl", "inputs/mmlb_questions.jsonl")
        for cond in ("clean", "photo"):
            zf.write(ROOT / "results" / "reads" / f"rapidocr_{cond}.jsonl", f"inputs/rapidocr_{cond}.jsonl")
        for f in sorted((ROOT / "data" / "mmlb" / "pages").rglob("*.png")):
            zf.write(f, f"mmlb_pages/{f.relative_to(ROOT / 'data' / 'mmlb' / 'pages').as_posix()}")
        for name in ("param2_small", "indic_en_small"):
            for f in sorted((ROOT / "data" / name).rglob("*")):
                if f.is_file() and ".cache" not in f.parts:
                    zf.write(f, f"{name}/{f.relative_to(ROOT / 'data' / name).as_posix()}")
        real = ROOT / "data" / "real_photos" / "pages.jsonl"
        if real.exists():  # real phone photos (scripts/real_photos_prepare.py): paths relative to inputs/
            rows = [json.loads(line) for line in open(real, encoding="utf-8")]
            for r in rows:
                src = ROOT / r["image"]
                r["image"] = src.relative_to(ROOT / "data" / "real_photos").as_posix()
                zf.write(src, f"inputs/{r['image']}")
            zf.writestr("inputs/real_pages.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
            print(f"added {len(rows)} real photos")
    print(f"built extra.zip: {z.stat().st_size / 1e6:.1f} MB")
    ref = f"{user}/{EXTRA}"
    (folder / "dataset-metadata.json").write_text(json.dumps({"title": EXTRA, "id": ref,
                                                              "licenses": [{"name": "other"}]}), encoding="utf-8")
    exists = EXTRA in kaggle("datasets", "list", "--mine", "--search", EXTRA, check=False)
    print(kaggle("datasets", *(["version", "-m", "update"] if exists else ["create"]), "-p", str(folder))[-300:])
    for _ in range(60):
        if "ready" in kaggle("datasets", "status", ref, check=False).lower():
            print("extra dataset ready")
            return
        time.sleep(10)
    raise SystemExit("extra dataset still processing; retry")


BOOT = r'''
import base64, hashlib, json, os, shutil, subprocess, sys, time, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

START = time.time()
JOB = json.loads(base64.b64decode("__JOB__").decode())
FILES = {name: base64.b64decode(src).decode() for name, src in JOB["code"].items()}


def log(*a):
    print(f"[boot {time.time() - START:6.0f}s]", *a, flush=True)


inp = Path("/kaggle/input")
def find(name, want_dir=None):
    for p in sorted(inp.rglob(name)):
        if want_dir is None or p.is_dir() == want_dir:
            return p
    return None

root = Path("/tmp/root")
(root / "data" / "mmlb").mkdir(parents=True, exist_ok=True)
extra = find("inputs", True)
if extra is None:  # dataset kept as a zip
    z = find("extra.zip")
    with zipfile.ZipFile(z) as zf:
        zf.extractall("/tmp/extra")
    base = Path("/tmp/extra")
else:
    base = extra.parent
shutil.copytree(base / "inputs", root / "inputs", dirs_exist_ok=True)
pages = find("pages.jsonl").parent                     # kaha-inputs/pages
os.symlink(pages, root / "data" / "pages")
os.symlink(base / "mmlb_pages", root / "data" / "mmlb" / "pages")
cards = find("card", True)
cards_root = cards.parent.parent if cards else None    # .../reads/card -> run output root
log("cards:", cards_root, "| pages:", pages)

models = {"patram": find("patram_small", True), "param2": base / "param2_small", "indic_en": base / "indic_en_small"}
dirs = {}
for name, src in models.items():
    dst = Path(f"/tmp/models/{name}")
    shutil.copytree(src, dst, dirs_exist_ok=True)
    dirs[name] = dst


def fetch(f):
    import requests
    dst = Path("/tmp/models") / f["path"]
    want = Path(f["path"])
    for cand in sorted(inp.rglob(want.name)):       # stored by scripts/kaggle_weights.py: nothing to expire
        if cand.is_file() and cand.parent.name == want.parent.name and cand.stat().st_size == f["size"]:
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            os.symlink(cand, dst)
            return f"{f['path']} from Kaggle input {cand.parent.parent}"
    h, n = hashlib.sha256(), 0
    with requests.get(f["url"], stream=True, timeout=120) as resp:
        if resp.status_code != 200:
            raise RuntimeError(f"{f['path']}: HTTP {resp.status_code}")
        with open(dst, "wb") as out:
            for chunk in resp.iter_content(1 << 23):
                out.write(chunk)
                h.update(chunk)
                n += len(chunk)
    if n != f["size"] or h.hexdigest() != f["sha256"]:
        raise RuntimeError(f"{f['path']}: size or sha256 mismatch")
    return f"{f['path']} {n / 1e9:.2f} GB ok"


with ThreadPoolExecutor(4) as ex:
    for msg in ex.map(fetch, JOB["files"]):
        log(msg)
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *JOB["pip"]], capture_output=True, text=True)
log("pip exit", r.returncode, (r.stdout + r.stderr)[-1500:] if r.returncode else "")
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.6"], capture_output=True, text=True)
for name, src in FILES.items():
    Path(f"/tmp/{name}").write_text(src)
args = [sys.executable, "/tmp/gpu_answer.py", "--data", str(root), "--out", "/kaggle/working",
        "--patram", str(dirs["patram"]), "--param2", str(dirs["param2"]), "--indic-en", str(dirs["indic_en"]),
        "--search-module", "/tmp/search.py", "--max-minutes", str(JOB["max_minutes"]),
        "--pipelines", JOB["pipelines"], "--conditions", JOB.get("conditions", ""),
        "--fill-cards", JOB.get("fill_cards", ""), "--reader", "/tmp/gpu_read.py",
        "--job-regex", JOB.get("job_regex", ""), "--only-conditions", JOB.get("only_conditions", "")]
if cards_root:
    args += ["--cards", str(cards_root)]
log("starting", " ".join(args[2:]))
log("exit", subprocess.run(args).returncode)
'''


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--pipelines", default="P1")
    ap.add_argument("--conditions", default="")
    ap.add_argument("--fill-cards", default="", help="e.g. photo,clean: read cards the card run did not finish")
    ap.add_argument("--job-regex", default="", help="only answer jobs whose id matches this regex")
    ap.add_argument("--only-conditions", default="", help="embed and rank only these conditions, e.g. real")
    ap.add_argument("--inputs-dataset", default="kahaan-inputs",
                    help="Kaggle dataset with the page images (ours was created before the project was renamed)")
    ap.add_argument("--hours", type=float, default=3.0)
    ap.add_argument("--max-minutes", type=float, default=160)
    ap.add_argument("--skip-data", action="store_true")
    ap.add_argument("--cards-kernel", default="kaha-read-cards")
    ap.add_argument("--weights-kernels", default="",
                    help="comma list of notebooks made by scripts/kaggle_weights.py (weights without expiring links)")
    a = ap.parse_args()
    user = username()
    if not a.skip_data:
        build_extra(user)
    files = (signed_weight_links(MODEL_ID, MODEL_REVISION, prefix="patram/")
             + signed_weight_links(*PARAM2, prefix="param2/")
             + signed_weight_links(*INDIC_EN, suffixes=(".safetensors",), prefix="indic_en/"))
    print(f"{len(files)} weight links, {sum(f['size'] for f in files) / 1e9:.1f} GB")
    code = {"gpu_answer.py": (ROOT / "scripts" / "gpu_answer.py").read_text(encoding="utf-8"),
            "gpu_read.py": (ROOT / "scripts" / "gpu_read.py").read_text(encoding="utf-8"),
            "search.py": (ROOT / "kaha" / "search.py").read_text(encoding="utf-8")}
    job = {"files": files, "pip": PIP, "max_minutes": a.max_minutes, "pipelines": a.pipelines,
           "conditions": a.conditions, "fill_cards": a.fill_cards, "job_regex": a.job_regex,
           "only_conditions": a.only_conditions,
           "code": {k: base64.b64encode(v.encode()).decode() for k, v in code.items()}}
    folder = BUILD / "kernels" / a.name
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    (folder / "run.py").write_text(BOOT.replace("__JOB__", base64.b64encode(json.dumps(job).encode()).decode()),
                                   encoding="utf-8")
    meta = {"id": f"{user}/{a.name}", "title": a.name, "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "dataset_sources": [f"{user}/{a.inputs_dataset}", f"{user}/{EXTRA}"], "competition_sources": [],
            "kernel_sources": ([f"{user}/{a.cards_kernel}"] if a.cards_kernel else [])
            + [f"{user}/{k}" for k in a.weights_kernels.split(",") if k]}
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(kaggle("kernels", "push", "-p", str(folder), "--accelerator", "NvidiaTeslaT4", "-t",
                 str(int(a.hours * 3600))).strip())


if __name__ == "__main__":
    main()
