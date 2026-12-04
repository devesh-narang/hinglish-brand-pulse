"""Sample wrong predictions for the error analysis.

    python -m brandpulse.errors --tag hing-roberta

Takes the saved test-set logits of a model, picks 30 wrong predictions at
random (fixed seed, so the sample is not cherry-picked), and writes them to
reports/results/errors_<tag>.csv with an empty "cause" column. The causes are
then filled in by hand and summarised in reports/error_analysis.md.
Also prints how errors relate to code-mixing (share of Hindi words).
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from brandpulse.config import ID2LABEL, REPORTS, SEED
from brandpulse.data.sentimix import load_processed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n", type=int, default=30)
    args = ap.parse_args()
    test = load_processed("test")
    logits = np.load(REPORTS / "results" / f"{args.tag}_test_logits.npy")
    probs = np.exp(logits - logits.max(1, keepdims=True))
    probs /= probs.sum(1, keepdims=True)
    test["pred"] = [ID2LABEL[i] for i in probs.argmax(1)]
    test["confidence"] = probs.max(1)
    test["correct"] = test.pred == test.label

    bins = pd.cut(test.hindi_share, [-0.01, 0.33, 0.66, 1.0], labels=["mostly English", "mixed", "mostly Hindi"])
    print("accuracy by code-mixing level:")
    print(test.groupby(bins, observed=True).correct.agg(["mean", "size"]).round(3))
    print("\nconfusions:")
    print(pd.crosstab(test.label, test.pred))

    wrong = test[~test.correct].sample(args.n, random_state=SEED)
    out = wrong[["uid", "text", "label", "pred", "confidence", "hindi_share"]].assign(cause="")
    path = REPORTS / "results" / f"errors_{args.tag}.csv"
    out.to_csv(path, index=False, encoding="utf-8")
    print("\nwrote", path)


if __name__ == "__main__":
    main()
