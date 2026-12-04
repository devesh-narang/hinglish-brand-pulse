"""Domain adaptation: from political tweets to brand comments.

Finding that motivated this file: the SentiMix-only baseline scores 0.68
macro-F1 on SentiMix test but only ~0.28 on brand comments. It calls most
complaints "neutral" because SentiMix is mostly politics and its idea of
"neutral" is very broad. A benchmark score does not transfer by itself.

Fix: train on a mix of
  * SentiMix train (14k tweets, general Hinglish),
  * the CC-BY YouTube Hinglish set (3.2k comments, right platform),
  * our brand training comments (right domain), up-weighted.
The weight is chosen on a validation split carved from the brand training
comments; the 200 gold comments are only used for the final score.

For transformers it is a second fine-tuning stage that starts from the
SentiMix model, so the model keeps its Hinglish knowledge.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from brandpulse.config import ID2LABEL, LABEL2ID, MODELS, REPORTS, SEED, set_seed
from brandpulse.data import youtube_hf
from brandpulse.data.labels import load_labeled, split_gold
from brandpulse.data.sentimix import load_processed
from brandpulse.metrics import plot_confusion, save_json, sentiment_report
from brandpulse.normalize import normalize


def brand_splits():
    train, gold = split_gold(load_labeled())
    val = train.sample(frac=0.15, random_state=SEED)
    return train.drop(val.index), val, gold, train


def tfidf_domain(weights=(1, 3, 5, 10)):
    from brandpulse.baseline import make_pipeline

    set_seed()
    btr, bval, gold, ball = brand_splits()
    sm, yt = load_processed("train"), youtube_hf.load()

    def fit(brand_df, w):
        X = [normalize(t) for t in list(sm.text) + list(yt.text) + list(brand_df.text)]
        y = list(sm.label) + list(yt.label) + list(brand_df.sentiment)
        sw = np.r_[np.ones(len(sm)), np.full(len(yt), 2.0), np.full(len(brand_df), float(w))]
        return make_pipeline(0.5).fit(X, y, clf__sample_weight=sw)

    best_w, best_f1 = None, -1
    for w in weights:
        f1 = f1_score(bval.sentiment, fit(btr, w).predict([normalize(t) for t in bval.text]), average="macro")
        print(f"  brand weight {w}: brand-val macro-F1 {f1:.3f}")
        if f1 > best_f1:
            best_w, best_f1 = w, f1
    pipe = fit(ball, best_w)  # refit on all brand training comments
    return pipe, best_w, best_f1, gold


def evaluate_on_gold_and_benchmark(predict_fn, gold, tag):
    test = load_processed("test")
    rep_gold = sentiment_report(gold.sentiment, predict_fn(list(gold.text)))
    rep_sm = sentiment_report(test.label, predict_fn(list(test.text)))
    plot_confusion(gold.sentiment, predict_fn(list(gold.text)),
                   f"{tag} on 200 brand comments (macro-F1 {rep_gold['macro_f1']:.3f})", f"cm_brand_{tag}.png")
    return rep_gold, rep_sm


def transformer_stage2(base_dir: Path, epochs=4, lr=2e-5, batch=16):
    """Continue fine-tuning a SentiMix model on YouTube + brand comments."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from brandpulse.aspects import MultiLabelData, _trainer

    set_seed()
    btr, bval, gold, _ = brand_splits()
    yt = youtube_hf.load()
    tok = AutoTokenizer.from_pretrained(base_dir)
    model = AutoModelForSequenceClassification.from_pretrained(base_dir)
    # brand comments repeated 3x so they are not drowned by the 3.2k YouTube set
    tr = pd.concat([yt[["text", "label"]],
                    *[btr.rename(columns={"sentiment": "label"})[["text", "label"]]] * 3], ignore_index=True)

    def enc(texts):
        return tok([normalize(t) for t in texts], truncation=True, max_length=96)

    def metric(p):
        return {"macro_f1": f1_score(p.label_ids, p.predictions.argmax(-1), average="macro")}

    tr_ds = MultiLabelData(enc(tr.text), [LABEL2ID[x] for x in tr.label])
    va_ds = MultiLabelData(enc(bval.text), [LABEL2ID[x] for x in bval.sentiment])
    out = Path(str(base_dir) + "_domain")
    trainer = _trainer(model, tok, tr_ds, va_ds, out / "ckpt", epochs, lr, batch, metric, "macro_f1")
    trainer.train()
    trainer.save_model(str(out))
    tok.save_pretrained(str(out))

    model = trainer.model.eval()

    @torch.no_grad()
    def predict(texts):
        labels = []
        for i in range(0, len(texts), 64):
            e = tok([normalize(t) for t in texts[i:i + 64]], truncation=True, max_length=96,
                    padding=True, return_tensors="pt")
            labels += [ID2LABEL[j] for j in model(**e).logits.argmax(-1).tolist()]
        return labels

    return out, predict, gold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transformer", type=Path, default=None,
                    help="SentiMix model folder (models/sentiment_<tag>) to adapt; omit for TF-IDF only")
    args = ap.parse_args()
    res_path = REPORTS / "results" / "domain.json"
    results = json.loads(res_path.read_text()) if res_path.exists() else {}

    if args.transformer is None:
        # before/after for the baseline
        with open(MODELS / "baseline.pkl", "rb") as fh:
            sm_only = pickle.load(fh)["pipeline"]
        _, _, gold, _ = brand_splits()
        g, s = evaluate_on_gold_and_benchmark(lambda t: sm_only.predict([normalize(x) for x in t]), gold,
                                              "baseline_sentimix_only")
        results["baseline_sentimix_only"] = {"brand_gold": g, "sentimix_test": s}
        pipe, w, val_f1, gold = tfidf_domain()
        g, s = evaluate_on_gold_and_benchmark(lambda t: pipe.predict([normalize(x) for x in t]), gold,
                                              "baseline_domain")
        results["baseline_domain"] = {"brand_gold": g, "sentimix_test": s, "brand_weight": w, "brand_val_f1": val_f1}
        with open(MODELS / "baseline_domain.pkl", "wb") as fh:
            from brandpulse.normalize import FULL_NORM
            pickle.dump({"pipeline": pipe, "norm": FULL_NORM, "labels": list(pipe.classes_)}, fh)
    else:
        tag = args.transformer.name.removeprefix("sentiment_")
        # stage 1 only (SentiMix) on brand gold
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.transformer)
        m = AutoModelForSequenceClassification.from_pretrained(args.transformer).eval()

        @torch.no_grad()
        def pred1(texts):
            out = []
            for i in range(0, len(texts), 64):
                e = tok([normalize(t) for t in texts[i:i + 64]], truncation=True, max_length=96,
                        padding=True, return_tensors="pt")
                out += [ID2LABEL[j] for j in m(**e).logits.argmax(-1).tolist()]
            return out

        _, _, gold, _ = brand_splits()
        g, s = evaluate_on_gold_and_benchmark(pred1, gold, f"{tag}_sentimix_only")
        results[f"{tag}_sentimix_only"] = {"brand_gold": g, "sentimix_test": s}
        out, pred2, gold = transformer_stage2(args.transformer)
        g, s = evaluate_on_gold_and_benchmark(pred2, gold, f"{tag}_domain")
        results[f"{tag}_domain"] = {"brand_gold": g, "sentimix_test": s, "path": str(out)}

    for k, v in results.items():
        print(f"{k:32s} brand-gold {v['brand_gold']['macro_f1']:.3f}   sentimix-test {v['sentimix_test']['macro_f1']:.3f}")
    save_json(results, res_path)


if __name__ == "__main__":
    main()
