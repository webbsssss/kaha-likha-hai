"""Publish the free CPU demo to a Hugging Face Space.

    python scripts/deploy_space.py [--repo <user>/kahaan-likha-hai]

Uploads the app, the search code, the questions, Patram's page cards and recorded answers. The policy PDFs are
downloaded by the Space itself from the insurers' URLs at start-up (see app.py), so they are not uploaded.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build" / "space"

SPACE_README = """---
title: Kahaan Likha Hai
emoji: 📄
colorFrom: green
colorTo: yellow
sdk: gradio
app_file: app.py
pinned: false
license: apache-2.0
short_description: Ask your health insurance policy in Hindi or English
models:
  - bharatgenai/Patram1.5-7B
  - bharatgenai/Param2-Embedding-1.4B
---

# Kahaan Likha Hai? · कहाँ लिखा है?

Ask a health insurance policy a question in Hindi or English and see the page it is written on.

This free Space has no GPU. It searches 7 public policies (281 pages) using the page readings that
**BharatGen Patram 1.5** made on a GPU, and shows Patram's recorded answers for the evaluated questions, with the
quoted words boxed on the page. To run Patram live on your own PDF or phone photos, use the Kaggle notebook or
`python app.py --live` from the repository: https://github.com/webbsssss/kahaan-likha-hai
"""


def main() -> None:
    from huggingface_hub import HfApi

    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=None)
    a = ap.parse_args()
    api = HfApi()
    repo = a.repo or f"{api.whoami()['name']}/kahaan-likha-hai"
    shutil.rmtree(BUILD, ignore_errors=True)
    BUILD.mkdir(parents=True)
    for f in ("app.py",):
        shutil.copy(ROOT / f, BUILD / f)
    (BUILD / "kahaan").mkdir()
    for f in ("__init__.py", "search.py", "highlight.py", "metrics.py"):
        shutil.copy(ROOT / "kahaan" / f, BUILD / "kahaan" / f)
    (BUILD / "scripts").mkdir()
    shutil.copy(ROOT / "scripts" / "fetch_corpus.py", BUILD / "scripts" / "fetch_corpus.py")
    (BUILD / "data" / "questions").mkdir(parents=True)
    shutil.copy(ROOT / "data" / "corpus.json", BUILD / "data" / "corpus.json")
    shutil.copy(ROOT / "data" / "questions" / "questions.jsonl", BUILD / "data" / "questions" / "questions.jsonl")
    # Patram's page cards (clean pages) and every recorded answer file.
    src = ROOT / "results" / "kaggle" / "kahaan-read-cards" / "reads" / "card" / "clean"
    shutil.copytree(src, BUILD / "results" / "kaggle" / "kahaan-read-cards" / "reads" / "card" / "clean")
    for f in (ROOT / "results" / "kaggle").glob("*/answers.jsonl"):
        dst = BUILD / "results" / "kaggle" / f.parent.name / "answers.jsonl"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(f, dst)
    (BUILD / "requirements.txt").write_text("pypdfium2>=4.30\nrequests>=2.32\npillow>=11.0\nnumpy>=2.0\n",
                                            encoding="utf-8")
    (BUILD / "README.md").write_text(SPACE_README, encoding="utf-8")
    api.create_repo(repo, repo_type="space", space_sdk="gradio", exist_ok=True)
    api.upload_folder(repo_id=repo, repo_type="space", folder_path=str(BUILD),
                      commit_message="Kahaan Likha Hai demo (CPU, recorded Patram 1.5 readings)")
    print(f"https://huggingface.co/spaces/{repo}")


if __name__ == "__main__":
    main()
