"""Out-of-domain check set: 3,190 hand-labelled Hinglish YouTube comments.

Source: https://huggingface.co/datasets/shae2977/hinglish-youtube-sentiments-dataset
License: CC-BY-4.0 (attribution in README).

SentiMix is Twitter (lots of politics). Our product reads YouTube comments
about brands. This set lets us measure how much accuracy we lose when the
platform changes, without touching the SentiMix test set.
"""

from __future__ import annotations

import pandas as pd

from brandpulse.config import RAW
from brandpulse.normalize import clean

PATH = RAW / "yt_hf" / "yt.csv"


def load() -> pd.DataFrame:
    df = pd.read_csv(PATH)
    df = df.rename(columns={"comment": "raw_text", "sentiment": "label"})
    df["label"] = df["label"].str.strip().str.lower()
    df["text"] = df["raw_text"].astype(str).map(clean)
    df = df[df["text"].str.len() > 0].drop_duplicates("text").reset_index(drop=True)
    return df[["video_id", "raw_text", "text", "label"]]
