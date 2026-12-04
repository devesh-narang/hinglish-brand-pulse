"""Run the models over a file of comments and save predictions for the app.

    python -m brandpulse.score                       # simulated demo timeline
    python -m brandpulse.score --input data/raw/youtube/comments_20261204.parquet

Input needs columns: brand, text, published_at (likes optional).
Synthetic demo output is also copied to app/demo/ so the public demo can show
it; scored REAL YouTube comments stay in data/ (gitignored) per YouTube terms.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from brandpulse.config import PROCESSED, ROOT
from brandpulse.predict import BrandPulse

APP_DEMO = ROOT / "app" / "demo" / "scored_demo.parquet"


def score(df: pd.DataFrame, bp: BrandPulse) -> pd.DataFrame:
    t0 = time.perf_counter()
    preds = bp.predict(df.text.astype(str).tolist())
    secs = time.perf_counter() - t0
    out = df.copy()
    out["sentiment"] = [p.sentiment for p in preds]
    out["confidence"] = [max(p.sentiment_probs.values()) for p in preds]
    out["aspects"] = [p.aspects for p in preds]
    out["sarcasm"] = [p.sarcasm for p in preds]
    print(f"scored {len(out)} comments in {secs:.1f}s ({secs / len(out) * 1000:.1f} ms each) with {bp.backend}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=PROCESSED / "demo_comments.parquet")
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--tfidf-only", action="store_true")
    args = ap.parse_args()
    if args.input == PROCESSED / "demo_comments.parquet" and not args.input.exists():
        from brandpulse.demo_data import build

        PROCESSED.mkdir(parents=True, exist_ok=True)
        build().to_parquet(args.input, index=False)
    df = pd.read_parquet(args.input)
    bp = BrandPulse(prefer_transformers=not args.tfidf_only)
    out = score(df, bp)
    out.attrs["backend"] = str(bp.backend)
    dest = args.output or PROCESSED / f"scored_{args.input.stem}.parquet"
    # parquet cannot store dicts of varying keys well: keep aspects as JSON text
    store = out.assign(aspects=out.aspects.map(lambda d: json.dumps(d, ensure_ascii=False)))
    store.to_parquet(dest, index=False)
    print("saved", dest)
    if (df.get("source") == "synthetic-simulated").all():
        APP_DEMO.parent.mkdir(parents=True, exist_ok=True)
        store.to_parquet(APP_DEMO, index=False)
        print("copied to", APP_DEMO)


if __name__ == "__main__":
    main()
