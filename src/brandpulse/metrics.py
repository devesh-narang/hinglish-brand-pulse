"""Shared evaluation helpers so every model is scored the same way."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from brandpulse.config import FIGURES, SENTIMENTS


def sentiment_report(y_true, y_pred, labels=SENTIMENTS) -> dict:
    rep = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    return {
        "macro_f1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "accuracy": rep["accuracy"] if "accuracy" in rep else float(np.mean(np.array(y_true) == np.array(y_pred))),
        "per_class_f1": {c: rep[c]["f1-score"] for c in labels},
        "support": {c: int(rep[c]["support"]) for c in labels},
    }


def plot_confusion(y_true, y_pred, title: str, filename: str, labels=SENTIMENTS) -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(4.2, 3.6), dpi=150)
    ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=0)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cm[i, j]}\n{cm_norm[i, j]:.0%}", ha="center", va="center",
                    color="white" if cm_norm[i, j] > 0.55 else "#1f2937", fontsize=8)
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    path = FIGURES / filename
    fig.savefig(path)
    plt.close(fig)
    return path


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
