"""CPU inference speed, plus ONNX export and int8 quantization.

    python -m brandpulse.speed --model models/sentiment_hing-roberta_domain

Measures milliseconds per comment for:
  * TF-IDF baseline
  * the transformer in PyTorch (fp32)
  * the same model exported to ONNX (fp32)
  * ONNX with dynamic int8 quantization (weights stored as 8-bit integers,
    about 4x smaller, usually 2-3x faster on CPU, small accuracy cost)
Each is timed one comment at a time (what the "paste a comment" box does) and
in batches of 32 (what scoring a week of comments does).
"""

from __future__ import annotations

import argparse
import pickle
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

from brandpulse.config import ID2LABEL, MODELS, REPORTS
from brandpulse.data.labels import load_labeled, split_gold
from brandpulse.metrics import save_json
from brandpulse.normalize import normalize


def timeit(fn, texts, batch, repeats=1):
    fn(texts[:batch])  # warm-up
    t0 = time.perf_counter()
    for _ in range(repeats):
        for i in range(0, len(texts), batch):
            fn(texts[i:i + batch])
    return (time.perf_counter() - t0) / (repeats * len(texts)) * 1000


def export_onnx(model_dir: Path, out_dir: Path) -> Path:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
    dummy = tok(["ek chhota sa example"], return_tensors="pt")
    path = out_dir / "model.onnx"
    torch.onnx.export(model, (dummy["input_ids"], dummy["attention_mask"]), str(path),
                      input_names=["input_ids", "attention_mask"], output_names=["logits"],
                      dynamic_axes={"input_ids": {0: "b", 1: "s"}, "attention_mask": {0: "b", 1: "s"},
                                    "logits": {0: "b"}}, opset_version=17, dynamo=False)
    tok.save_pretrained(out_dir)
    return path


def quantize(onnx_path: Path) -> Path:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    q = onnx_path.with_name("model_int8.onnx")
    quantize_dynamic(str(onnx_path), str(q), weight_type=QuantType.QInt8)
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--n", type=int, default=200)
    args = ap.parse_args()
    torch.set_num_threads(4)  # a typical small cloud CPU / laptop budget

    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    import onnxruntime as ort

    _, gold = split_gold(load_labeled())
    texts = [normalize(t) for t in gold.text][: args.n]
    labels = list(gold.sentiment)[: args.n]
    res = {"n_comments": len(texts), "threads": 4}

    with open(MODELS / "baseline_domain.pkl", "rb") as fh:
        pipe = pickle.load(fh)["pipeline"]
    res["tfidf"] = {"ms_single": timeit(pipe.predict, texts, 1), "ms_batch32": timeit(pipe.predict, texts, 32),
                    "macro_f1": f1_score(labels, pipe.predict(texts), average="macro")}

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model).eval()

    @torch.no_grad()
    def pt(batch):
        e = tok(batch, truncation=True, max_length=96, padding=True, return_tensors="pt")
        return [ID2LABEL[i] for i in model(**e).logits.argmax(-1).tolist()]

    res["pytorch_fp32"] = {"ms_single": timeit(pt, texts, 1), "ms_batch32": timeit(pt, texts, 32),
                           "macro_f1": f1_score(labels, pt(texts), average="macro"),
                           "size_mb": sum(p.numel() for p in model.parameters()) * 4 / 1e6}

    onnx_dir = MODELS / "onnx" / args.model.name
    onnx_path = export_onnx(args.model, onnx_dir)
    q_path = quantize(onnx_path)
    for name, path in (("onnx_fp32", onnx_path), ("onnx_int8", q_path)):
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])

        def run(batch, sess=sess):
            e = tok(batch, truncation=True, max_length=96, padding=True, return_tensors="np")
            logits = sess.run(None, {"input_ids": e["input_ids"].astype(np.int64),
                                     "attention_mask": e["attention_mask"].astype(np.int64)})[0]
            return [ID2LABEL[i] for i in logits.argmax(-1)]

        size = path.stat().st_size / 1e6
        if name == "onnx_fp32" and (path.parent / "model.onnx.data").exists():
            size += (path.parent / "model.onnx.data").stat().st_size / 1e6
        res[name] = {"ms_single": timeit(run, texts, 1), "ms_batch32": timeit(run, texts, 32),
                     "macro_f1": f1_score(labels, run(texts), average="macro"), "size_mb": size}
    for k, v in res.items():
        if isinstance(v, dict):
            print(f"{k:14s} single {v['ms_single']:7.2f} ms  batch32 {v['ms_batch32']:6.2f} ms/comment  "
                  f"F1 {v['macro_f1']:.3f}  {v.get('size_mb', 0):.0f} MB")
    save_json(res, REPORTS / "results" / "speed.json")


if __name__ == "__main__":
    main()
