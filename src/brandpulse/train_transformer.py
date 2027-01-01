"""Fine-tune a pretrained multilingual encoder for 3-class sentiment.

Same script runs on a laptop CPU and on a free Colab/Kaggle GPU; the
notebook in notebooks/ just calls ``main`` with GPU-friendly settings.

Design choices, in plain words:
* Model selection uses the dev split only (early stopping on dev macro-F1).
  The test split is predicted once, at the very end.
* Dynamic padding: each batch is padded to its own longest comment instead of
  a fixed 128 tokens. Tweets are short, so this roughly halves training time.
* Early stopping with patience 2: stop when dev macro-F1 has not improved for
  two evaluations in a row, and keep the best checkpoint, not the last.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from sklearn.metrics import f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

from brandpulse.config import ID2LABEL, LABEL2ID, MODELS, REPORTS, RUNS, SEED, set_seed
from brandpulse.data import youtube_hf
from brandpulse.data.sentimix import load_processed
from brandpulse.metrics import plot_confusion, save_json, sentiment_report
from brandpulse.normalize import FULL_NORM, NO_NORM, normalize

SHORT_NAMES = {
    "google/muril-base-cased": "muril",
    "l3cube-pune/hing-roberta": "hing-roberta",
    "xlm-roberta-base": "xlmr",
    "FacebookAI/xlm-roberta-base": "xlmr",
}


def to_dataset(df, tok, max_len, norm_cfg):
    texts = [normalize(t, norm_cfg) for t in df.text]
    enc = tok(texts, truncation=True, max_length=max_len)
    data = dict(enc)
    if "label" in df:
        data["labels"] = [LABEL2ID[label] for label in df.label]
    return Dataset.from_dict(data), texts


def compute_metrics(pred):
    logits, labels = pred
    return {"macro_f1": f1_score(labels, logits.argmax(-1), average="macro")}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="l3cube-pune/hing-roberta")
    ap.add_argument("--epochs", type=float, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=96)
    ap.add_argument("--no-norm", action="store_true")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--evals-per-epoch", type=int, default=2)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--save-model", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="use only N training tweets (smoke test)")
    ap.add_argument("--freeze-embeddings", action="store_true",
                    help="keep the word-embedding table fixed (much faster on CPU; see docs)")
    ap.add_argument("--skip-ood", action="store_true", help="skip the YouTube out-of-domain evaluation")
    ap.add_argument("--resume", default=None, help="checkpoint folder to resume from, or 'auto' for the latest")
    args = ap.parse_args(argv)

    set_seed(args.seed)
    norm_cfg = NO_NORM if args.no_norm else FULL_NORM
    tag = args.tag or SHORT_NAMES.get(args.model, args.model.split("/")[-1]) + ("_nonorm" if args.no_norm else "")
    out_dir = RUNS / tag

    tok = AutoTokenizer.from_pretrained(args.model)
    train_df, dev_df, test_df = (load_processed(s) for s in ("train", "dev", "test"))
    if args.limit:
        train_df = train_df.sample(args.limit, random_state=args.seed)
        dev_df, test_df = dev_df.head(args.limit // 2), test_df.head(args.limit // 2)
    ds_train, _ = to_dataset(train_df, tok, args.max_len, norm_cfg)
    ds_dev, _ = to_dataset(dev_df, tok, args.max_len, norm_cfg)
    ds_test, _ = to_dataset(test_df, tok, args.max_len, norm_cfg)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=3, id2label=ID2LABEL, label2id=LABEL2ID
    )
    if args.freeze_embeddings:
        # The word-embedding table holds ~190M of the ~280M parameters (250k-word
        # vocabulary x 768). Freezing it keeps the pretrained word meanings and
        # skips the optimizer update for 2/3 of the model: ~3x faster on CPU.
        emb = model.get_input_embeddings()
        for p in emb.parameters():
            p.requires_grad = False
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable parameters: {trainable / 1e6:.1f}M of {model.num_parameters() / 1e6:.1f}M")
    steps_per_epoch = int(np.ceil(len(ds_train) / args.batch))
    eval_steps = max(10, steps_per_epoch // args.evals_per_epoch)
    gpu = torch.cuda.is_available()

    targs = TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=64,
        warmup_steps=int(0.1 * steps_per_epoch * args.epochs),  # 10% warm-up
        weight_decay=0.01,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=eval_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_steps=50,
        seed=args.seed,
        data_seed=args.seed,
        fp16=gpu,
        report_to="none",
        dataloader_num_workers=0,
    )
    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=ds_train,
        eval_dataset=ds_dev,
        processing_class=tok,
        data_collator=DataCollatorWithPadding(tok),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )
    t0 = time.time()
    resume = True if args.resume == "auto" else args.resume
    trainer.train(resume_from_checkpoint=resume)
    train_minutes = (time.time() - t0) / 60

    dev_f1 = trainer.evaluate(ds_dev)["eval_macro_f1"]
    test_logits = trainer.predict(ds_test).predictions
    test_pred = [ID2LABEL[i] for i in test_logits.argmax(-1)]
    rep = sentiment_report(test_df.label, test_pred)

    # Out-of-domain: hand-labelled YouTube comments (never used for training)
    rep_yt = None
    if not args.skip_ood:
        yt = youtube_hf.load()
        ds_yt, _ = to_dataset(yt, tok, args.max_len, norm_cfg)
        yt_pred = [ID2LABEL[i] for i in trainer.predict(ds_yt).predictions.argmax(-1)]
        rep_yt = sentiment_report(yt.label, yt_pred)

    rep.update({
        "model": tag, "hf_model": args.model, "dev_macro_f1": dev_f1,
        "youtube_ood": rep_yt, "train_minutes": train_minutes,
        "device": "cuda" if gpu else "cpu", "args": vars(args),
        "best_checkpoint": trainer.state.best_model_checkpoint,
    })
    print(json.dumps({k: v for k, v in rep.items() if k != "args"}, indent=1))
    res = REPORTS / "results"
    save_json(rep, res / f"{tag}_test.json")
    np.save(res / f"{tag}_test_logits.npy", test_logits)
    plot_confusion(test_df.label, test_pred, f"{tag} (test, macro-F1 {rep['macro_f1']:.3f})", f"cm_{tag}.png")

    if args.save_model:
        final = (RUNS if tag.startswith("smoke") else MODELS) / f"sentiment_{tag}"
        trainer.save_model(str(final))
        tok.save_pretrained(str(final))
        (final / "norm.json").write_text(json.dumps({"normalize": not args.no_norm}))
    return rep


if __name__ == "__main__":
    main()
