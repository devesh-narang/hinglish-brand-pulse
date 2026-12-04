"""Assemble a self-contained folder to push to a Hugging Face Space.

    python scripts/build_space.py            # -> build/space/
    python scripts/build_space.py --with-transformers

The Space gets the app, the package, the small TF-IDF models, the synthetic
demo data and the result files. With --with-transformers it also copies the
fine-tuned sentiment, aspect and aspect-sentiment models (about 3.3 GB; Spaces
stores large files with Git LFS / Xet automatically). Without it the Space
runs on the TF-IDF models, which start in seconds on the free CPU tier.
"""

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPACE_README = """---
title: Hinglish Brand Pulse
emoji: 📈
colorFrom: red
colorTo: green
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Aspect-based sentiment for Hinglish brand comments
---

Demo of [Hinglish Brand Pulse](https://github.com/devesh-narang/hinglish-brand-pulse).
The dashboard uses synthetic comments and a simulated timeline; see the repository README.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "build" / "space")
    ap.add_argument("--with-transformers", action="store_true")
    args = ap.parse_args()
    out = args.out
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "*.npy")
    for d in ("src", "app", "docs", ".streamlit"):
        shutil.copytree(ROOT / d, out / d, ignore=ignore)
    shutil.copytree(ROOT / "reports", out / "reports", ignore=ignore)
    shutil.copytree(ROOT / "data" / "labeled" / "synthetic", out / "data" / "labeled" / "synthetic")
    (out / "models").mkdir()
    for f in ("baseline_domain.pkl", "aspects_tfidf.pkl"):
        shutil.copy2(ROOT / "models" / f, out / "models" / f)
    if args.with_transformers:
        for d in sorted((ROOT / "models").glob("sentiment_*_domain")) + [ROOT / "models" / "aspect_detector",
                                                                          ROOT / "models" / "aspect_sentiment"]:
            if d.exists():
                shutil.copytree(d, out / "models" / d.name, ignore=shutil.ignore_patterns("ckpt", "checkpoint-*"))
    for f in ("Dockerfile", "requirements-app.txt", "LICENSE"):
        if (ROOT / f).exists():
            shutil.copy2(ROOT / f, out / f)
    (out / "README.md").write_text(SPACE_README, encoding="utf-8")
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e6
    print(f"Space folder ready: {out} ({size:.0f} MB)")


if __name__ == "__main__":
    main()
