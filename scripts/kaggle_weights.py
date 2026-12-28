"""Store the model weights in the output of two small CPU notebooks on Kaggle.

    python scripts/kaggle_weights.py

GPU jobs wait in Kaggle's queue, sometimes for more than an hour, and Hugging Face download links expire after about
an hour. CPU notebooks start at once, so they fetch the weights while the links are fresh (checking size and sha256)
and keep them as notebook output. GPU jobs launched with --weights-kernels read the files from there and only fall
back to the links when a file is missing.
"""
from __future__ import annotations

import base64
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kaggle_answer_launch import INDIC_EN, PARAM2  # noqa: E402
from kaggle_launch import BUILD, MODEL_ID, MODEL_REVISION, kaggle, signed_weight_links, username  # noqa: E402

BOOT = r'''
import base64, hashlib, json, time
from pathlib import Path

import requests

FILES = json.loads(base64.b64decode("__FILES__").decode())
t0 = time.time()
for f in FILES:
    dst = Path("/kaggle/working") / f["path"]
    dst.parent.mkdir(parents=True, exist_ok=True)
    h, n = hashlib.sha256(), 0
    with requests.get(f["url"], stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(dst, "wb") as out:
            for chunk in r.iter_content(1 << 23):
                out.write(chunk)
                h.update(chunk)
                n += len(chunk)
    if n != f["size"] or h.hexdigest() != f["sha256"]:
        raise SystemExit(f"{f['path']}: size or sha256 mismatch")
    print(f"{f['path']} {n / 1e9:.2f} GB ok ({time.time() - t0:.0f} s)", flush=True)
'''


def push(name: str, files: list[dict], user: str) -> None:
    folder = BUILD / "kernels" / name
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    src = BOOT.replace("__FILES__", base64.b64encode(json.dumps(files).encode()).decode())
    (folder / "run.py").write_text(src, encoding="utf-8")
    meta = {"id": f"{user}/{name}", "title": name, "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_internet": True,
            "dataset_sources": [], "competition_sources": [], "kernel_sources": []}
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"{name}: {len(files)} files, {sum(f['size'] for f in files) / 1e9:.1f} GB:",
          kaggle("kernels", "push", "-p", str(folder)).strip()[-120:])


def main() -> None:
    user = username()
    push("kaha-weights-patram", signed_weight_links(MODEL_ID, MODEL_REVISION, prefix="patram/"), user)
    push("kaha-weights-small", signed_weight_links(*PARAM2, prefix="param2/")
         + signed_weight_links(*INDIC_EN, suffixes=(".safetensors",), prefix="indic_en/"), user)


if __name__ == "__main__":
    main()
