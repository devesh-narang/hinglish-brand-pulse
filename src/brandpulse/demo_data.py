"""Build the SIMULATED 12-week timeline the demo app shows until real YouTube
comments are collected.

What is real and what is not:
* The comment texts are the synthetic, Claude-written labelled comments.
* The dates and likes are simulated. Three "incident" weeks are planted on
  purpose so the spike alert has something to find:
    - Swiggy, week 10: delivery complaints pile up (e.g. a rain week)
    - Zomato, week 7: app / payment failures
    - Mamaearth, week 9: product-quality complaints after a launch
  Planting known incidents lets us check the alert logic finds exactly those
  weeks (a unit test does this) - like a fire drill.
* The app labels every chart built from this file as "simulated".

Run real collection with `python -m brandpulse.data.youtube` once a
YOUTUBE_API_KEY is in .env, then `python -m brandpulse.score --input <file>`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from brandpulse.config import PROCESSED, SEED
from brandpulse.data.labels import load_labeled

N_WEEKS = 12
LAST_WEEK_START = pd.Timestamp("2026-11-23")  # a Monday
INCIDENTS = {  # brand -> (week index 0..11, aspect that spikes)
    "Swiggy": (9, "delivery"),
    "Zomato": (6, "app_website"),
    "Mamaearth": (8, "product_quality"),
}


def build(seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = load_labeled()
    weeks = [LAST_WEEK_START - pd.Timedelta(weeks=N_WEEKS - 1 - i) for i in range(N_WEEKS)]
    rows = []
    for brand, g in df.groupby("brand"):
        g = g.sample(frac=1.0, random_state=seed)
        week_idx = rng.integers(0, N_WEEKS, size=len(g))
        if brand in INCIDENTS:
            w, aspect = INCIDENTS[brand]
            is_incident = g.aspects.map(lambda d, a=aspect: d.get(a) == "negative").to_numpy()
            # most matching complaints land in the incident week, the rest spread out
            move = is_incident & (rng.random(len(g)) < 0.75)
            week_idx[move] = w
            # and the incident week loses some happy comments
            shift_away = (g.sentiment == "positive").to_numpy() & (week_idx == w) & (rng.random(len(g)) < 0.6)
            others = [i for i in range(N_WEEKS) if i != w]
            week_idx[shift_away] = rng.choice(others, size=int(shift_away.sum()))
        for (_, r), wi in zip(g.iterrows(), week_idx):
            ts = weeks[wi] + pd.Timedelta(seconds=int(rng.integers(0, 7 * 24 * 3600)))
            rows.append({"comment_id": r.id, "brand": brand, "text": r.text,
                         "published_at": ts.tz_localize("UTC"),
                         "likes": int(rng.geometric(0.25) - 1 + (rng.random() < 0.05) * rng.integers(20, 300)),
                         "source": "synthetic-simulated"})
    return pd.DataFrame(rows).sort_values("published_at").reset_index(drop=True)


if __name__ == "__main__":
    out = build()
    PROCESSED.mkdir(parents=True, exist_ok=True)
    out.to_parquet(PROCESSED / "demo_comments.parquet", index=False)
    print(len(out), out.groupby("brand").size().to_dict())
