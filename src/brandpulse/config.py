"""Paths, label sets and the random seed, kept in one place so every script agrees."""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
LABELED = DATA / "labeled"
MODELS = ROOT / "models"
# Training checkpoints and smoke-test output are big (several GB each), so they go on
# D: when it exists, keeping C: free. Override with BRANDPULSE_RUNS; falls back to
# models/runs on machines without D: (Colab, Kaggle, CI).
_D_RUNS = Path("D:/Dell/ml-runs/hinglish-brand-pulse")
RUNS = Path(os.environ["BRANDPULSE_RUNS"]) if os.environ.get("BRANDPULSE_RUNS") else (
    _D_RUNS if Path("D:/Dell").exists() else MODELS / "runs")
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

SEED = 42

SENTIMENTS = ["negative", "neutral", "positive"]
LABEL2ID = {label: i for i, label in enumerate(SENTIMENTS)}
ID2LABEL = {i: label for label, i in LABEL2ID.items()}

ASPECTS = [
    "price",
    "product_quality",
    "delivery",
    "customer_service",
    "ads_campaign",
    "packaging",
    "app_website",
    "other",
]

ASPECT_DESCRIPTIONS = {
    "price": "price, cost, discounts, offers, value for money",
    "product_quality": "how good the product or food itself is, durability, taste, effect",
    "delivery": "delivery speed, late or missing orders, delivery partner behaviour",
    "customer_service": "support, refunds, replacements, complaints handling",
    "ads_campaign": "the ad, video, jingle, celebrity, influencer or campaign itself",
    "packaging": "box, seal, leakage, damaged or tampered packing, plastic use",
    "app_website": "app or website bugs, crashes, payment failures, UI",
    "other": "anything about the brand that fits none of the above",
}

BRANDS = ["boAt", "Mamaearth", "Zomato", "Swiggy", "Nykaa"]


def set_seed(seed: int = SEED) -> None:
    """Fix every random number generator we use so results can be reproduced."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass
