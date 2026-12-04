"""Baseline: TF-IDF over character n-grams + logistic regression.

Why character n-grams? Hinglish has no fixed spelling: "nahi", "nhi" and
"nai" are the same word. Word-level features treat them as three unrelated
words, but they share the pieces "n", "h", "i", "nh", "hi". Character 2-5
grams give the model overlapping clues and need no Hindi dictionary.

The C value (how strongly we regularise) is picked on the dev split only.
"""

from __future__ import annotations

import argparse
import pickle
import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import FeatureUnion, Pipeline

from brandpulse.config import MODELS, REPORTS, SEED, SENTIMENTS, set_seed
from brandpulse.data.sentimix import load_processed
from brandpulse.metrics import plot_confusion, save_json, sentiment_report
from brandpulse.normalize import FULL_NORM, NO_NORM, NormConfig, normalize


def make_pipeline(C: float = 1.0) -> Pipeline:
    features = FeatureUnion(
        [
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                                     sublinear_tf=True, max_features=300_000)),
            ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2,
                                     sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")),
        ]
    )
    clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced", random_state=SEED)
    return Pipeline([("features", features), ("clf", clf)])


def prep(texts, cfg: NormConfig):
    return [normalize(t, cfg) for t in texts]


def train(cfg: NormConfig = FULL_NORM, grid=(0.25, 0.5, 1.0, 2.0, 4.0)):
    set_seed()
    train_df, dev_df = load_processed("train"), load_processed("dev")
    Xtr, Xdev = prep(train_df.text, cfg), prep(dev_df.text, cfg)
    best = (None, -1.0, None)
    for C in grid:
        pipe = make_pipeline(C).fit(Xtr, train_df.label)
        f1 = f1_score(dev_df.label, pipe.predict(Xdev), average="macro")
        print(f"  C={C:<5} dev macro-F1={f1:.4f}")
        if f1 > best[1]:
            best = (C, f1, pipe)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-norm", action="store_true")
    args = ap.parse_args()
    cfg = NO_NORM if args.no_norm else FULL_NORM
    tag = "baseline_nonorm" if args.no_norm else "baseline"

    C, dev_f1, pipe = train(cfg)
    test_df = load_processed("test")
    Xte = prep(test_df.text, cfg)
    t0 = time.perf_counter()
    pred = pipe.predict(Xte)
    per_comment_ms = (time.perf_counter() - t0) / len(Xte) * 1000

    rep = sentiment_report(test_df.label, pred)
    rep.update({"model": tag, "C": C, "dev_macro_f1": dev_f1, "cpu_ms_per_comment_batch": per_comment_ms})
    print(rep)
    save_json(rep, REPORTS / "results" / f"{tag}_test.json")
    plot_confusion(test_df.label, pred, f"Baseline TF-IDF+LR (test, macro-F1 {rep['macro_f1']:.3f})",
                   f"cm_{tag}.png")
    MODELS.mkdir(exist_ok=True)
    with open(MODELS / f"{tag}.pkl", "wb") as fh:
        pickle.dump({"pipeline": pipe, "norm": cfg, "labels": SENTIMENTS}, fh)
    np.save(REPORTS / "results" / f"{tag}_test_pred.npy", np.array(pred))


if __name__ == "__main__":
    main()
