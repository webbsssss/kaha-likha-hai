"""Run Patram 1.5 reads in a PRIVATE Kaggle notebook (free GPU T4 x2), driven from this machine.

    python scripts/kaggle_launch.py --smoke                       # 4 pages, both tasks, batching check
    python scripts/kaggle_launch.py --spec data/specs/full.json --name kahaan-read-full --hours 6

What it does:
  1. Makes (once) a private Kaggle dataset `<user>/kahaan-inputs` with the page images, pages.jsonl and Patram's
     small files (code, tokenizer, configs; Apache-2.0). Use --update-data after re-rendering pages.
  2. Asks Hugging Face, with your local login, for short-lived (about 1 hour) download links to the three weight
     files. The token itself never leaves this machine; the notebook checks each file's sha256.
  3. Pushes a private GPU notebook that installs the pinned packages, downloads the weights, and runs
     scripts/gpu_read.py. Results land in the notebook's output (/kaggle/working).
Fetch results with scripts/kaggle_fetch.py.
"""
from __future__ import annotations

import argparse
import base64
import json
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
MODEL_ID = "bharatgenai/Patram1.5-7B"
MODEL_REVISION = "02bef1fe7f87ee19288aacca852a7314567e3d96"
DATASET_SLUG = "kahaan-inputs"
PIP = ["torch==2.10.0", "torchvision", "transformers==4.57.6", "accelerate", "einops"]


def kaggle_exe() -> str:
    exe = Path(sys.executable).parent / ("kaggle.exe" if sys.platform == "win32" else "kaggle")
    return str(exe) if exe.exists() else "kaggle"


def kaggle(*args: str, check: bool = True) -> str:
    r = subprocess.run([kaggle_exe(), *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = (r.stdout or "") + (r.stderr or "")
    if check and r.returncode != 0:
        raise SystemExit(f"kaggle {' '.join(args[:2])} failed:\n{out[-1500:]}")
    return out


def username() -> str:
    for line in kaggle("config", "view").splitlines():
        if line.strip().startswith("- username:"):
            return line.split(":", 1)[1].strip()
    raise SystemExit("could not read the Kaggle username; run `kaggle auth login`")


def build_inputs(user: str, update: bool) -> None:
    ref = f"{user}/{DATASET_SLUG}"
    exists = DATASET_SLUG in kaggle("datasets", "list", "--mine", "--search", DATASET_SLUG, check=False)
    if exists and not update:
        print(f"dataset {ref} already exists (use --update-data to replace it)")
        return
    folder = BUILD / "kaggle_inputs"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    zpath = folder / "inputs.zip"
    small = ROOT / "data" / "patram_small"
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.write(ROOT / "data" / "pages.jsonl", "pages/pages.jsonl")
        for sub in ("clean", "photo"):
            for f in sorted((ROOT / "data" / "pages" / sub).rglob("*")):
                if f.is_file():
                    zf.write(f, f"pages/{f.relative_to(ROOT / 'data' / 'pages').as_posix()}")
        for f in sorted(small.rglob("*")):
            if f.is_file() and ".cache" not in f.parts:
                zf.write(f, f"patram_small/{f.relative_to(small).as_posix()}")
    print(f"built {zpath.name}: {zpath.stat().st_size / 1e6:.1f} MB")
    meta = {"title": DATASET_SLUG, "id": ref, "licenses": [{"name": "other"}]}
    (folder / "dataset-metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    t0 = time.time()
    if exists:
        print(kaggle("datasets", "version", "-p", str(folder), "-m", "update pages"))
    else:
        print(kaggle("datasets", "create", "-p", str(folder)))
    print(f"uploaded in {time.time() - t0:.0f}s; waiting for Kaggle to process it")
    for _ in range(90):
        status = kaggle("datasets", "status", ref, check=False).strip().lower()
        if "ready" in status:
            print("dataset ready")
            return
        time.sleep(10)
    raise SystemExit(f"dataset {ref} is still processing; run again in a minute")


def signed_weight_links(repo: str = MODEL_ID, revision: str = MODEL_REVISION,
                        suffixes: tuple[str, ...] = (".safetensors",), prefix: str = "") -> list[dict]:
    from huggingface_hub import HfApi, get_token

    token = get_token()
    if not token:
        raise SystemExit("not logged in to Hugging Face; run `hf auth login`")
    info = HfApi().model_info(repo, revision=revision, files_metadata=True)
    files = []
    for s in info.siblings:
        if not s.rfilename.endswith(suffixes) or not s.lfs:
            continue
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{s.rfilename}"
        r = requests.head(url, headers={"Authorization": f"Bearer {token}"}, allow_redirects=False, timeout=30)
        if r.status_code not in (301, 302, 307) or "location" not in r.headers:
            raise SystemExit(f"no download link for {repo}/{s.rfilename} (HTTP {r.status_code}); accept the licence")
        files.append({"path": prefix + s.rfilename, "size": s.size, "sha256": s.lfs.sha256, "url": r.headers["location"]})
    return files


BOOT = r'''
import base64, hashlib, json, os, shutil, subprocess, sys, time, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

START = time.time()
JOB = json.loads(base64.b64decode("__JOB__").decode())
READER = base64.b64decode("__READER__").decode()


def log(*a):
    print(f"[boot {time.time() - START:6.0f}s]", *a, flush=True)


log("python", sys.version.split()[0])
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"],
                     capture_output=True, text=True).stdout, flush=True)

inp = Path("/kaggle/input")
pages_jsonl = next(iter(sorted(inp.rglob("pages.jsonl"))), None)
if pages_jsonl is None:
    z = next(iter(sorted(inp.rglob("inputs.zip"))))
    with zipfile.ZipFile(z) as zf:
        zf.extractall("/tmp/inputs")
    base = Path("/tmp/inputs")
    pages_jsonl = next(base.rglob("pages.jsonl"))
else:
    base = inp
small = next(p for p in sorted(base.rglob("patram_small")) if p.is_dir())
log("inputs:", pages_jsonl.parent, "|", small)

model_dir = Path("/tmp/patram")
shutil.copytree(small, model_dir, dirs_exist_ok=True)


def fetch(f):
    import requests
    dst = model_dir / f["path"]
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


with ThreadPoolExecutor(3) as ex:  # first, while the short-lived links are fresh
    for msg in ex.map(fetch, JOB["files"]):
        log(msg)

r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *JOB["pip"]], capture_output=True, text=True)
log("pip install exit", r.returncode, (r.stdout + r.stderr)[-2000:] if r.returncode else "")

Path("/tmp/gpu_read.py").write_text(READER)
args = [sys.executable, "/tmp/gpu_read.py", "--pages", str(pages_jsonl.parent), "--out", "/kaggle/working",
        "--model", str(model_dir)]
if JOB.get("smoke"):
    args.append("--smoke")
else:
    Path("/tmp/spec.json").write_text(json.dumps(JOB["spec"]))
    args += ["--spec", "/tmp/spec.json"]
log("starting reader")
code = subprocess.run(args).returncode
log("reader exit", code)
'''


def push_kernel(user: str, name: str, job: dict, hours: float) -> None:
    folder = BUILD / "kernels" / name
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    reader = (ROOT / "scripts" / "gpu_read.py").read_text(encoding="utf-8")
    code = (BOOT.replace("__JOB__", base64.b64encode(json.dumps(job).encode()).decode())
                .replace("__READER__", base64.b64encode(reader.encode()).decode()))
    (folder / "run.py").write_text(code, encoding="utf-8")
    meta = {"id": f"{user}/{name}", "title": name, "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "dataset_sources": [f"{user}/{DATASET_SLUG}"], "competition_sources": [], "kernel_sources": []}
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    out = kaggle("kernels", "push", "-p", str(folder), "--accelerator", "NvidiaTeslaT4", "-t", str(int(hours * 3600)))
    print(out.strip())
    if "error" in out.lower() and "successfully" not in out.lower():
        raise SystemExit("the notebook was not started")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--spec", help="JSON spec for gpu_read.py")
    ap.add_argument("--name", default="kahaan-patram-smoke")
    ap.add_argument("--hours", type=float, default=0.75)
    ap.add_argument("--update-data", action="store_true")
    a = ap.parse_args()
    if not a.smoke and not a.spec:
        raise SystemExit("give --smoke or --spec")
    user = username()
    print("kaggle user:", user)
    build_inputs(user, a.update_data)
    files = signed_weight_links()
    print(f"made {len(files)} short-lived weight links ({sum(f['size'] for f in files) / 1e9:.1f} GB)")
    job = {"pip": PIP, "files": files, "smoke": a.smoke}
    if a.spec:
        job["spec"] = json.loads(Path(a.spec).read_text(encoding="utf-8"))
    push_kernel(user, a.name, job, a.hours)
    print(f"status: python scripts/kaggle_fetch.py {a.name} --status")


if __name__ == "__main__":
    main()
