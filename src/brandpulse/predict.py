"""One object that turns raw comments into predictions. Used by the app.

It loads the best available model for each step and falls back to the small
TF-IDF models when a transformer folder is missing, so the demo still runs on
a machine (or a free Hugging Face Space) without the large weights.
"""

from __future__ import annotations

import json
import pickle
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from brandpulse.config import ASPECTS, ID2LABEL, MODELS
from brandpulse.normalize import FULL_NORM, normalize

SARCASM_CUES = re.compile(
    r"(🙂|🙃|👏|😏|\bwah\b|\bwow\b|\bkamaal\b|\bthanks?\b.*\b(for nothing|🙂)|\bkya baat\b|\bgreat\b.*\b(only|whole|sirf|bas)\b)",
    re.I,
)
NEG_CUES = re.compile(
    r"\b(late|ghante|ghanta|din|hafte|toot|kharab|bekar|bakwas|nahi|nhi|refund|wait|pighl|thand|sirf|bas|only|whole|fossils?)\b",
    re.I,
)


def sarcasm_flag(text: str) -> bool:
    """Cheap heuristic: praise words or 🙂/🙃/👏 next to a complaint cue.

    It is a *flag for a human to look at*, not a classifier; see docs for why
    we did not train one (no labelled Hinglish sarcasm data for brands).
    """
    return bool(SARCASM_CUES.search(text)) and bool(NEG_CUES.search(text))


@dataclass
class Prediction:
    text: str
    sentiment: str
    sentiment_probs: dict
    aspects: dict = field(default_factory=dict)  # aspect -> sentiment
    aspect_probs: dict = field(default_factory=dict)
    sarcasm: bool = False


class BrandPulse:
    def __init__(self, models_dir: Path = MODELS, prefer_transformers: bool = True, aspect_threshold: float = 0.5):
        self.models_dir = Path(models_dir)
        self.threshold = aspect_threshold
        self.sent_model = self.sent_tok = None
        self.det_model = self.det_tok = None
        self.pair_model = self.pair_tok = None
        self.backend = {}

        sent_dirs = sorted(self.models_dir.glob("sentiment_*"))
        best = self._best_sentiment_dir(sent_dirs) if prefer_transformers else None
        if best is not None:
            self.sent_tok, self.sent_model = self._load(best)
            self.backend["sentiment"] = best.name
        else:
            name = "baseline_domain.pkl" if (self.models_dir / "baseline_domain.pkl").exists() else "baseline.pkl"
            with open(self.models_dir / name, "rb") as fh:
                self.baseline = pickle.load(fh)
            self.backend["sentiment"] = f"tfidf ({name.removesuffix('.pkl')})"

        if prefer_transformers and (self.models_dir / "aspect_detector" / "config.json").exists():
            self.det_tok, self.det_model = self._load(self.models_dir / "aspect_detector")
            self.backend["aspects"] = "transformer"
        else:
            with open(self.models_dir / "aspects_tfidf.pkl", "rb") as fh:
                self.aspect_tfidf = pickle.load(fh)
            self.backend["aspects"] = "tfidf"

        if prefer_transformers and (self.models_dir / "aspect_sentiment" / "config.json").exists():
            self.pair_tok, self.pair_model = self._load(self.models_dir / "aspect_sentiment")
            self.backend["aspect_sentiment"] = "transformer-pair"
        else:
            self.backend["aspect_sentiment"] = "overall-sentiment"

    # ------------------------------------------------------------------ utils
    def _best_sentiment_dir(self, dirs):
        """Prefer a domain-adapted model (scored on brand-val), else the
        SentiMix model with the best dev macro-F1."""
        domain = [d for d in dirs if d.name.endswith("_domain") and (d / "config.json").exists()]
        if domain:
            return domain[0]
        best, best_f1 = None, -1
        for d in dirs:
            res = self.models_dir.parent / "reports" / "results" / f"{d.name.removeprefix('sentiment_')}_test.json"
            f1 = json.loads(res.read_text())["dev_macro_f1"] if res.exists() else 0
            if (d / "config.json").exists() and f1 > best_f1:
                best, best_f1 = d, f1
        return best

    @staticmethod
    def _load(path):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        torch.set_num_threads(max(1, torch.get_num_threads()))
        return AutoTokenizer.from_pretrained(path), AutoModelForSequenceClassification.from_pretrained(path).eval()

    def _logits(self, tok, model, a, b=None, max_len=96):
        import torch

        with torch.no_grad():
            enc = tok(a, b, truncation=True, max_length=max_len, padding=True, return_tensors="pt")
            return model(**enc).logits.numpy()

    # ------------------------------------------------------------- predict
    def predict(self, texts: list[str], batch: int = 32) -> list[Prediction]:
        out: list[Prediction] = []
        for i in range(0, len(texts), batch):
            out.extend(self._predict_batch(texts[i:i + batch]))
        return out

    def _predict_batch(self, texts):
        norm = [normalize(t, FULL_NORM) for t in texts]
        if self.sent_model is not None:
            lg = self._logits(self.sent_tok, self.sent_model, norm)
            probs = np.exp(lg - lg.max(1, keepdims=True))
            probs /= probs.sum(1, keepdims=True)
            labels = [ID2LABEL[i] for i in probs.argmax(1)]
            classes = [ID2LABEL[i] for i in range(3)]
        else:
            pipe = self.baseline["pipeline"]
            probs = pipe.predict_proba(norm)
            classes = list(pipe.classes_)
            labels = [classes[i] for i in probs.argmax(1)]

        if self.det_model is not None:
            ap = 1 / (1 + np.exp(-self._logits(self.det_tok, self.det_model, norm)))
        else:
            ap = np.asarray(self.aspect_tfidf.predict_proba(norm))

        preds = []
        pair_t, pair_idx = [], []
        for k, t in enumerate(texts):
            found = [ASPECTS[j] for j in np.nonzero(ap[k] > self.threshold)[0]]
            pred = Prediction(text=t, sentiment=labels[k],
                              sentiment_probs={c: float(p) for c, p in zip(classes, probs[k])},
                              aspect_probs={a: float(p) for a, p in zip(ASPECTS, ap[k])},
                              sarcasm=sarcasm_flag(t))
            for a in found:
                pair_t.append(norm[k])
                pair_idx.append((k, a))
            preds.append(pred)

        if pair_idx:
            if self.pair_model is not None:
                from brandpulse.aspects import ASPECT_NAMES

                names = [ASPECT_NAMES[a] for _, a in pair_idx]
                lg = self._logits(self.pair_tok, self.pair_model, names, pair_t, max_len=112)
                pair_labels = [ID2LABEL[i] for i in lg.argmax(1)]
            else:
                pair_labels = [preds[k].sentiment for k, _ in pair_idx]
            for (k, a), s in zip(pair_idx, pair_labels):
                preds[k].aspects[a] = s
        return preds
