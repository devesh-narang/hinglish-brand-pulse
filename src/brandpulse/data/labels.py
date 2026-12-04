"""Read the aspect-labelled brand comments and split them.

Labelled file format (one comment per line, '#' lines are comments)::

    overall|aspect_code<sign>,aspect_code<sign>|text
    -|d-,cs-|Order 2 ghante late aur support bekar

signs: + positive, 0 neutral, - negative.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from brandpulse.config import ASPECTS, LABELED, SEED

CODES = {
    "pr": "price",
    "q": "product_quality",
    "d": "delivery",
    "cs": "customer_service",
    "ad": "ads_campaign",
    "pk": "packaging",
    "app": "app_website",
    "o": "other",
}
SIGN = {"+": "positive", "0": "neutral", "-": "negative"}
SIGN_BACK = {v: k for k, v in SIGN.items()}
CODE_BACK = {v: k for k, v in CODES.items()}
BRAND_FILES = {"boat": "boAt", "mamaearth": "Mamaearth", "zomato": "Zomato", "swiggy": "Swiggy", "nykaa": "Nykaa"}


def parse_line(line: str) -> dict | None:
    line = line.strip()
    if not line or line.startswith("#"):
        return None
    overall, aspects, text = line.split("|", 2)
    asp: dict[str, str] = {}
    for item in filter(None, aspects.split(",")):
        code, sign = item[:-1], item[-1]
        if code not in CODES or sign not in SIGN:
            raise ValueError(f"bad aspect label {item!r} in line: {line}")
        asp[CODES[code]] = SIGN[sign]
    if overall not in SIGN:
        raise ValueError(f"bad overall label {overall!r} in line: {line}")
    return {"text": text.strip(), "sentiment": SIGN[overall], "aspects": asp}


def format_line(sentiment: str, aspects: dict[str, str], text: str) -> str:
    asp = ",".join(f"{CODE_BACK[a]}{SIGN_BACK[s]}" for a, s in aspects.items())
    return f"{SIGN_BACK[sentiment]}|{asp}|{text}"


def load_labeled(folder: Path = LABELED / "synthetic") -> pd.DataFrame:
    rows = []
    # files are named <brand>.txt or <brand>_<batch>.txt, e.g. zomato_2.txt
    for path in sorted(folder.glob("*.txt")):
        stem = path.stem
        brand = BRAND_FILES.get(stem.split("_")[0])
        if brand is None:
            continue
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            rec = parse_line(line)
            if rec:
                rows.append({"id": f"{stem}-{i:04d}", "brand": brand, **rec})
    df = pd.DataFrame(rows).drop_duplicates("text").reset_index(drop=True)
    for a in ASPECTS:
        df[f"has_{a}"] = df.aspects.map(lambda d, a=a: int(a in d))
    return df


def split_gold(df: pd.DataFrame, n_gold: int = 200, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out n_gold comments (stratified by brand) as the test / gold set.

    The rest is used to train the aspect models. The gold set is the one you
    hand-check in the labeling tool; it is never used for training or tuning.
    """
    rng = np.random.default_rng(seed)
    per_brand = n_gold // df.brand.nunique()
    gold_idx = []
    for _, g in df.groupby("brand"):
        gold_idx.extend(rng.choice(g.index, size=min(per_brand, len(g)), replace=False))
    gold = df.loc[sorted(gold_idx)].reset_index(drop=True)
    train = df.drop(index=gold_idx).reset_index(drop=True)
    return train, gold
