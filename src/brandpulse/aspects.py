"""Aspect detection (multi-label) and aspect-level sentiment.

Two sub-problems:

1. Which aspects does the comment talk about?  -> multi-label classification.
   A comment can be about delivery AND customer service, so each aspect gets
   its own yes/no decision instead of picking one class.
   * baseline: TF-IDF + one logistic regression per aspect
   * main: a fine-tuned transformer with 8 sigmoid outputs
   * zero-shot: a multilingual NLI model asked "is this about delivery?"
     (no training labels needed; shows what you get for free)

2. For each detected aspect, what is the sentiment toward it?
   We feed the pair ("delivery", comment) to a classifier. Starting point is
   the SentiMix sentiment model, so it already knows Hinglish sentiment and
   only has to learn to focus on one aspect.
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion, Pipeline

from brandpulse.config import ASPECTS, ASPECT_DESCRIPTIONS, ID2LABEL, LABEL2ID, MODELS, REPORTS, SEED, set_seed
from brandpulse.data.labels import load_labeled, split_gold
from brandpulse.metrics import save_json, sentiment_report
from brandpulse.normalize import normalize

ASPECT_NAMES = {
    "price": "price",
    "product_quality": "product quality",
    "delivery": "delivery",
    "customer_service": "customer service",
    "ads_campaign": "ad or campaign",
    "packaging": "packaging",
    "app_website": "app or website",
    "other": "other",
}


def Y(df: pd.DataFrame) -> np.ndarray:
    return df[[f"has_{a}" for a in ASPECTS]].to_numpy()


def aspect_scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    per = f1_score(y_true, y_pred, average=None, zero_division=0)
    return {
        "micro_f1": f1_score(y_true, y_pred, average="micro", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "per_aspect_f1": dict(zip(ASPECTS, map(float, per))),
        "support": dict(zip(ASPECTS, map(int, y_true.sum(0)))),
    }


# --------------------------------------------------------------------- baseline
def tfidf_aspects(train: pd.DataFrame):
    feats = FeatureUnion([
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=1, sublinear_tf=True)),
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
    ])
    clf = OneVsRestClassifier(LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced",
                                                 random_state=SEED))
    pipe = Pipeline([("f", feats), ("clf", clf)])
    pipe.fit([normalize(t) for t in train.text], Y(train))
    return pipe


# ------------------------------------------------------------- transformer
class MultiLabelData(torch.utils.data.Dataset):
    def __init__(self, enc, labels=None):
        self.enc, self.labels = enc, labels

    def __len__(self):
        return len(self.enc["input_ids"])

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        if self.labels is not None:
            item["labels"] = self.labels[i]
        return item


def _trainer(model, tok, train_ds, eval_ds, out_dir, epochs, lr, batch, metric_fn, metric_name):
    from transformers import DataCollatorWithPadding, EarlyStoppingCallback, Trainer, TrainingArguments

    args = TrainingArguments(
        output_dir=str(out_dir), num_train_epochs=epochs, learning_rate=lr,
        per_device_train_batch_size=batch, per_device_eval_batch_size=64,
        warmup_steps=int(0.1 * epochs * -(-len(train_ds) // batch)), weight_decay=0.01, eval_strategy="epoch", save_strategy="epoch",
        save_total_limit=1, load_best_model_at_end=True, metric_for_best_model=metric_name,
        greater_is_better=True, logging_steps=20, seed=SEED, report_to="none",
    )
    return Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=eval_ds,
                   processing_class=tok, data_collator=DataCollatorWithPadding(tok),
                   compute_metrics=metric_fn,
                   callbacks=[EarlyStoppingCallback(early_stopping_patience=3)])


def val_split(train: pd.DataFrame, frac: float = 0.15):
    """Carve a validation set out of the training comments for early stopping,
    so the gold/test comments are never used to pick a checkpoint."""
    val = train.sample(frac=frac, random_state=SEED)
    return train.drop(val.index).reset_index(drop=True), val.reset_index(drop=True)


def train_aspect_detector(train: pd.DataFrame, base: str, out: Path, epochs=12, lr=4e-5):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tr, va = val_split(train)
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForSequenceClassification.from_pretrained(
        base, num_labels=len(ASPECTS), problem_type="multi_label_classification",
        id2label=dict(enumerate(ASPECTS)), label2id={a: i for i, a in enumerate(ASPECTS)},
        ignore_mismatched_sizes=True,
    )

    def enc(df):
        return tok([normalize(t) for t in df.text], truncation=True, max_length=96)

    def metric(p):
        probs = 1 / (1 + np.exp(-p.predictions))
        return {"micro_f1": f1_score(p.label_ids, probs > 0.5, average="micro", zero_division=0)}

    tr_ds = MultiLabelData(enc(tr), Y(tr).astype(np.float32))
    va_ds = MultiLabelData(enc(va), Y(va).astype(np.float32))
    trainer = _trainer(model, tok, tr_ds, va_ds, out / "ckpt", epochs, lr, 16, metric, "micro_f1")
    trainer.train()
    trainer.save_model(str(out))
    tok.save_pretrained(str(out))
    return trainer


def pair_text(aspect: str, text: str) -> tuple[str, str]:
    return ASPECT_NAMES[aspect], normalize(text)


def pairs(df: pd.DataFrame) -> pd.DataFrame:
    rows = [{"id": r.id, "aspect": a, "text": r.text, "label": s}
            for r in df.itertuples() for a, s in r.aspects.items()]
    return pd.DataFrame(rows)


def train_aspect_sentiment(train: pd.DataFrame, base: str, out: Path, epochs=8, lr=3e-5):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tr, va = val_split(train)
    ptr, pva = pairs(tr), pairs(va)
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForSequenceClassification.from_pretrained(
        base, num_labels=3, id2label=ID2LABEL, label2id=LABEL2ID, ignore_mismatched_sizes=True)

    def enc(p):
        a, t = zip(*(pair_text(x.aspect, x.text) for x in p.itertuples()))
        return tok(list(a), list(t), truncation=True, max_length=112)

    def metric(p):
        return {"macro_f1": f1_score(p.label_ids, p.predictions.argmax(-1), average="macro")}

    tr_ds = MultiLabelData(enc(ptr), [LABEL2ID[x] for x in ptr.label])
    va_ds = MultiLabelData(enc(pva), [LABEL2ID[x] for x in pva.label])
    trainer = _trainer(model, tok, tr_ds, va_ds, out / "ckpt", epochs, lr, 16, metric, "macro_f1")
    trainer.train()
    trainer.save_model(str(out))
    tok.save_pretrained(str(out))
    return trainer


@torch.no_grad()
def predict_detector(model_dir: Path, texts, threshold=0.5, batch=32):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
    probs = []
    for i in range(0, len(texts), batch):
        enc = tok([normalize(t) for t in texts[i:i + batch]], truncation=True, max_length=96,
                  padding=True, return_tensors="pt")
        probs.append(torch.sigmoid(model(**enc).logits).numpy())
    probs = np.vstack(probs)
    return (probs > threshold).astype(int), probs


@torch.no_grad()
def predict_pairs(model_dir: Path, aspects, texts, batch=32):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
    out = []
    for i in range(0, len(texts), batch):
        a, t = zip(*(pair_text(x, y) for x, y in zip(aspects[i:i + batch], texts[i:i + batch])))
        enc = tok(list(a), list(t), truncation=True, max_length=112, padding=True, return_tensors="pt")
        out.extend(model(**enc).logits.argmax(-1).tolist())
    return [ID2LABEL[i] for i in out]


# ----------------------------------------------------------------- zero-shot
@torch.no_grad()
def zero_shot_nli(texts, model_name="MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
                  threshold=0.6, batch=16):
    """Zero-shot aspect tagging with a multilingual NLI model.

    For each (comment, aspect) we ask: does the comment entail
    "This comment is about <aspect description>."? No labelled data is used.
    """
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).eval()
    ent = [i for i, l in model.config.id2label.items() if l.lower().startswith("entail")][0]
    con = [i for i, l in model.config.id2label.items() if l.lower().startswith("contra")][0]
    hyps = [f"This comment is about {ASPECT_DESCRIPTIONS[a]}." for a in ASPECTS]
    scores = np.zeros((len(texts), len(ASPECTS)))
    flat = [(i, j) for i in range(len(texts)) for j in range(len(ASPECTS))]
    for k in range(0, len(flat), batch):
        chunk = flat[k:k + batch]
        enc = tok([texts[i] for i, _ in chunk], [hyps[j] for _, j in chunk], truncation=True,
                  max_length=160, padding=True, return_tensors="pt")
        logits = model(**enc).logits[:, [con, ent]]
        p = torch.softmax(logits, -1)[:, 1].numpy()
        for (i, j), s in zip(chunk, p):
            scores[i, j] = s
    return (scores > threshold).astype(int), scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="encoder for the aspect detector, e.g. a local hing-roberta folder")
    ap.add_argument("--sentiment-base", required=True, help="fine-tuned SentiMix model to start the pair model from")
    ap.add_argument("--skip-zero-shot", action="store_true")
    ap.add_argument("--zero-shot-model", default="MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7")
    ap.add_argument("--only-zero-shot", action="store_true", help="just add the zero-shot score to aspects.json")
    args = ap.parse_args()
    set_seed()

    df = load_labeled()
    train, gold = split_gold(df)
    res_path = REPORTS / "results" / "aspects.json"
    if args.only_zero_shot:
        res = json.loads(res_path.read_text(encoding="utf-8"))
        t0 = time.time()
        yz, _ = zero_shot_nli(list(gold.text), args.zero_shot_model)
        res["detector_zero_shot_nli"] = aspect_scores(Y(gold), yz)
        res["zero_shot_seconds"] = time.time() - t0
        print("zero-shot", res["detector_zero_shot_nli"])
        save_json(res, res_path)
        return
    res = {"n_train": len(train), "n_gold": len(gold)}
    print("train", len(train), "gold", len(gold))

    # 1a. TF-IDF baseline
    t0 = time.time()
    pipe = tfidf_aspects(train)
    yb = pipe.predict([normalize(t) for t in gold.text])
    res["detector_tfidf"] = aspect_scores(Y(gold), yb)
    with open(MODELS / "aspects_tfidf.pkl", "wb") as fh:
        pickle.dump(pipe, fh)
    print("tfidf", res["detector_tfidf"]["micro_f1"], f"{time.time()-t0:.0f}s")

    # 1b. fine-tuned transformer
    det_dir = MODELS / "aspect_detector"
    train_aspect_detector(train, args.base, det_dir)
    yt, probs = predict_detector(det_dir, list(gold.text))
    res["detector_transformer"] = aspect_scores(Y(gold), yt)
    print("transformer", res["detector_transformer"]["micro_f1"])

    # 1c. zero-shot NLI
    if not args.skip_zero_shot:
        t0 = time.time()
        yz, _ = zero_shot_nli(list(gold.text), args.zero_shot_model)
        res["detector_zero_shot_nli"] = aspect_scores(Y(gold), yz)
        res["zero_shot_seconds"] = time.time() - t0
        print("zero-shot", res["detector_zero_shot_nli"]["micro_f1"])

    # 2. aspect sentiment on gold aspects (isolates step 2 from step 1 errors)
    pair_dir = MODELS / "aspect_sentiment"
    train_aspect_sentiment(train, args.sentiment_base, pair_dir)
    pg = pairs(gold)
    pred = predict_pairs(pair_dir, list(pg.aspect), list(pg.text))
    res["aspect_sentiment_given_gold_aspects"] = sentiment_report(pg.label, pred)
    # end to end: detected aspect + its predicted sentiment must both match
    gold_set = {(r.id, r.aspect, r.label) for r in pg.itertuples()}
    det = [(gold.id[i], ASPECTS[j]) for i, j in zip(*np.nonzero(yt))]
    det_sent = predict_pairs(pair_dir, [a for _, a in det], [gold.set_index("id").text[i] for i, _ in det]) if det else []
    pred_set = {(i, a, s) for (i, a), s in zip(det, det_sent)}
    tp = len(gold_set & pred_set)
    prec = tp / max(len(pred_set), 1)
    rec = tp / max(len(gold_set), 1)
    res["end_to_end_aspect_sentiment_f1"] = 2 * prec * rec / max(prec + rec, 1e-9)
    print(json.dumps({k: v for k, v in res.items() if not isinstance(v, dict)}, indent=1))
    save_json(res, res_path)
    gold.assign(pred_aspects=[",".join(ASPECTS[j] for j in np.nonzero(r)[0]) for r in yt]).to_json(
        REPORTS / "results" / "aspects_gold_predictions.jsonl", orient="records", lines=True, force_ascii=False)


if __name__ == "__main__":
    main()
