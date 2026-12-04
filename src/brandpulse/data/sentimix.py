"""Load SemEval-2020 Task 9 (SentiMix Hinglish) from its CoNLL files.

Each tweet in the files looks like::

    meta    4330    neutral
    @       O
    Haan    Hin
    yaar    Hin

i.e. one token per line with a language tag (Hin / Eng / O). We rebuild the
tweet text from the tokens and keep the share of Hindi tokens as metadata
(useful for error analysis: does the model do worse on Hindi-heavy text?).

We keep the official split: train (14k) for training, dev (3k) for model
selection / early stopping, test (3k) touched only once for final numbers.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from brandpulse.config import PROCESSED, RAW
from brandpulse.normalize import clean

SENTIMIX_DIR = RAW / "sentimix"
FILES = {
    "train": "train_14k_split_conll.txt",
    "dev": "dev_3k_split_conll.txt",
    "test": "Hindi_test_unalbelled_conll_updated.txt",
}
TEST_LABELS = "test_labels_hinglish.txt"


def parse_conll(path: Path | str) -> pd.DataFrame:
    rows: list[dict] = []
    current: dict | None = None
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n").rstrip("\r")
            if not line.strip():
                continue
            parts = line.split("\t")
            if parts[0] == "meta":
                if current is not None:
                    rows.append(current)
                current = {
                    "uid": parts[1].strip(),
                    "label": parts[2].strip().lower() if len(parts) > 2 and parts[2].strip() else None,
                    "tokens": [],
                    "langs": [],
                }
            elif current is not None:
                current["tokens"].append(parts[0])
                current["langs"].append(parts[1] if len(parts) > 1 else "O")
    if current is not None:
        rows.append(current)

    records = []
    for r in rows:
        words = [lang for lang in r["langs"] if lang in ("Hin", "Eng")]
        records.append(
            {
                "uid": r["uid"],
                "raw_text": " ".join(r["tokens"]),
                "text": clean(" ".join(r["tokens"])),
                "label": r["label"],
                "hindi_share": (words.count("Hin") / len(words)) if words else 0.0,
                "n_tokens": len(r["tokens"]),
            }
        )
    return pd.DataFrame.from_records(records)


def load_split(name: str, data_dir: Path = SENTIMIX_DIR) -> pd.DataFrame:
    df = parse_conll(data_dir / FILES[name])
    if name == "test":
        labels = pd.read_csv(data_dir / TEST_LABELS, dtype={"Uid": str})
        labels.columns = ["uid", "gold"]
        labels["gold"] = labels["gold"].str.strip().str.lower()
        df = df.drop(columns="label").merge(labels, on="uid", how="inner").rename(columns={"gold": "label"})
    df = df[df["text"].str.len() > 0].reset_index(drop=True)
    df["split"] = name
    return df


def build_processed(out_dir: Path = PROCESSED) -> dict[str, pd.DataFrame]:
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = {name: load_split(name) for name in FILES}
    for name, df in splits.items():
        df.to_parquet(out_dir / f"sentimix_{name}.parquet", index=False)
    return splits


def load_processed(name: str, out_dir: Path = PROCESSED) -> pd.DataFrame:
    path = out_dir / f"sentimix_{name}.parquet"
    if not path.exists():
        build_processed(out_dir)
    return pd.read_parquet(path)


if __name__ == "__main__":
    for name, df in build_processed().items():
        print(name, len(df), df["label"].value_counts().to_dict())
