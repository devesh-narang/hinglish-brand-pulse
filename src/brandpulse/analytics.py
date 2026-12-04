"""Turn per-comment predictions into brand-level numbers, alerts and a report.

Input: one row per comment with columns
    brand, published_at, text, sentiment, aspects (dict aspect -> sentiment)

Everything here is plain pandas so it is easy to test and explain.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from brandpulse.config import ASPECTS

ASPECT_LABEL = {
    "price": "Price",
    "product_quality": "Product quality",
    "delivery": "Delivery",
    "customer_service": "Customer service",
    "ads_campaign": "Ads / campaign",
    "packaging": "Packaging",
    "app_website": "App / website",
    "other": "Other",
}


def weekly_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    """Per brand and ISO week (weeks start Monday): volume, share of each
    sentiment and net sentiment = %positive - %negative (range -1..1)."""
    d = df.copy()
    d["week"] = pd.to_datetime(d["published_at"]).dt.tz_localize(None).dt.to_period("W-SUN").dt.start_time
    counts = d.pivot_table(index=["brand", "week"], columns="sentiment", values="text",
                           aggfunc="count", fill_value=0)
    for s in ("negative", "neutral", "positive"):
        if s not in counts:
            counts[s] = 0
    counts = counts[["negative", "neutral", "positive"]]
    out = counts.copy()
    out["volume"] = counts.sum(axis=1)
    for s in ("negative", "neutral", "positive"):
        out[f"{s}_share"] = counts[s] / out["volume"]
    out["net_sentiment"] = out["positive_share"] - out["negative_share"]
    out = out.reset_index()
    out.columns.name = None
    return out


def explode_aspects(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (comment, aspect) with the aspect's sentiment."""
    rows = []
    for r in df.itertuples(index=False):
        for a, s in (r.aspects or {}).items():
            rows.append({"brand": r.brand, "published_at": r.published_at, "text": r.text,
                         "aspect": a, "aspect_sentiment": s,
                         "likes": getattr(r, "likes", 0)})
    return pd.DataFrame(rows, columns=["brand", "published_at", "text", "aspect", "aspect_sentiment", "likes"])


def aspect_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """Per brand and aspect: mentions, share of comments, and negative share."""
    ex = explode_aspects(df)
    if ex.empty:
        return pd.DataFrame(columns=["brand", "aspect", "mentions", "negative", "positive", "neutral",
                                     "negative_share", "mention_share"])
    t = ex.pivot_table(index=["brand", "aspect"], columns="aspect_sentiment", values="text",
                       aggfunc="count", fill_value=0)
    for s in ("negative", "neutral", "positive"):
        if s not in t:
            t[s] = 0
    t["mentions"] = t[["negative", "neutral", "positive"]].sum(axis=1)
    t["negative_share"] = t["negative"] / t["mentions"]
    t = t.reset_index()
    t.columns.name = None
    totals = df.groupby("brand").size().rename("brand_comments")
    t = t.merge(totals, on="brand")
    t["mention_share"] = t["mentions"] / t["brand_comments"]
    return t


def top_negative(df: pd.DataFrame, brand: str, aspect: str, n: int = 5) -> pd.DataFrame:
    ex = explode_aspects(df[df.brand == brand])
    ex = ex[(ex.aspect == aspect) & (ex.aspect_sentiment == "negative")]
    return ex.sort_values(["likes", "published_at"], ascending=[False, False]).head(n)


def rolling_zscore(series: pd.Series, window: int = 6, min_periods: int = 4,
                   min_std: float = 0.0) -> pd.Series:
    """z = (this week - mean of the previous `window` weeks) / their std.

    Only *previous* weeks are used (shift(1)), so a spike cannot hide itself by
    raising its own baseline. `min_std` puts a floor under the std: when the
    past few weeks happen to be very similar, the std is tiny and even a normal
    wobble would look like a huge z-score. The floor stops those false alarms.
    """
    past = series.shift(1).rolling(window, min_periods=min_periods)
    mean, std = past.mean(), past.std(ddof=0)
    std = std.clip(lower=min_std) if min_std > 0 else std.where(std > 1e-9, np.nan)
    return (series - mean) / std


def spike_alerts(weekly: pd.DataFrame, z_threshold: float = 2.5, min_volume: int = 15,
                 min_share: float = 0.25, window: int = 6, min_std: float = 0.08) -> pd.DataFrame:
    """Flag brand-weeks whose negative share jumps far above the recent normal.

    A week raises an alert when ALL hold:
      * z-score of negative share >= z_threshold (unusual for this brand)
      * at least min_volume comments that week (avoid 3-comment "spikes")
      * negative share >= min_share (avoid alerts on tiny absolute levels)
    min_std = 0.08 means "a swing of 8 percentage points is normal weekly noise".
    """
    out = []
    for brand, g in weekly.sort_values("week").groupby("brand"):
        g = g.copy()
        g["neg_z"] = rolling_zscore(g["negative_share"], window=window, min_std=min_std)
        g["alert"] = (g["neg_z"] >= z_threshold) & (g["volume"] >= min_volume) & (g["negative_share"] >= min_share)
        out.append(g)
    return pd.concat(out, ignore_index=True) if out else weekly.assign(neg_z=np.nan, alert=False)


def aspect_spike_alerts(df: pd.DataFrame, z_threshold: float = 3.0, min_count: int = 5,
                        window: int = 6, min_std: float = 1.0) -> pd.DataFrame:
    """Same idea per aspect: weekly count of NEGATIVE mentions of each aspect.

    Catches problems the overall number hides, e.g. an app outage at a brand
    whose comments are already mostly negative. min_std = 1 comment.
    """
    ex = explode_aspects(df)
    cols = ["brand", "aspect", "week", "negatives", "neg_z", "alert"]
    if ex.empty:
        return pd.DataFrame(columns=cols)
    ex["week"] = pd.to_datetime(ex.published_at).dt.tz_localize(None).dt.to_period("W-SUN").dt.start_time
    all_weeks = sorted(ex.week.unique())
    neg = ex[ex.aspect_sentiment == "negative"].groupby(["brand", "aspect", "week"]).size()
    out = []
    for brand in ex.brand.unique():
        for aspect in ASPECTS:
            s = (neg.loc[(brand, aspect)] if (brand, aspect) in neg.index.droplevel(2) else pd.Series(dtype=float))
            s = s.reindex(all_weeks, fill_value=0).astype(float)
            z = rolling_zscore(s, window=window, min_std=min_std)
            out.append(pd.DataFrame({"brand": brand, "aspect": aspect, "week": all_weeks,
                                     "negatives": s.values, "neg_z": z.values}))
    res = pd.concat(out, ignore_index=True)
    res["alert"] = (res.neg_z >= z_threshold) & (res.negatives >= min_count)
    return res[cols]


def aspect_week_shift(df: pd.DataFrame, brand: str, week: pd.Timestamp) -> pd.DataFrame:
    """Negative mentions per aspect: this week vs the average of the 4 weeks before."""
    ex = explode_aspects(df[df.brand == brand])
    if ex.empty:
        return pd.DataFrame()
    ex["week"] = pd.to_datetime(ex.published_at).dt.tz_localize(None).dt.to_period("W-SUN").dt.start_time
    neg = ex[ex.aspect_sentiment == "negative"].groupby(["week", "aspect"]).size().unstack(fill_value=0)
    neg = neg.reindex(columns=ASPECTS, fill_value=0)
    if week not in neg.index:
        neg.loc[week] = 0
    neg = neg.sort_index()
    prev = neg[neg.index < week].tail(4)
    base = prev.mean() if len(prev) else neg.loc[week] * 0
    res = pd.DataFrame({"this_week": neg.loc[week], "prev_4w_avg": base})
    res["change"] = res.this_week - res.prev_4w_avg
    return res.sort_values("change", ascending=False)


def weekly_report(df: pd.DataFrame, weekly_alerts: pd.DataFrame, brand: str,
                  week: pd.Timestamp | None = None) -> str:
    """A short Markdown report built only from model outputs (no LLM, no
    hand-written opinions), so every sentence can be traced to a number."""
    w = weekly_alerts[weekly_alerts.brand == brand].sort_values("week")
    if w.empty:
        return f"No data for {brand}."
    if week is None:
        week = w.week.max()
    cur = w[w.week == week]
    if cur.empty:
        return f"No comments for {brand} in the week of {week:%d %b %Y}."
    cur = cur.iloc[0]
    prev = w[w.week < week].tail(1)
    lines = [f"### {brand}: week of {week:%d %b %Y}", ""]
    lines.append(f"- **{int(cur.volume)} comments** analysed; net sentiment **{cur.net_sentiment:+.2f}** "
                 f"({cur.positive_share:.0%} positive, {cur.negative_share:.0%} negative).")
    if len(prev):
        p = prev.iloc[0]
        delta = cur.net_sentiment - p.net_sentiment
        direction = "up" if delta > 0.02 else "down" if delta < -0.02 else "flat"
        lines.append(f"- Versus the previous week: net sentiment {direction} ({delta:+.2f}), "
                     f"volume {int(cur.volume - p.volume):+d} comments.")
    if bool(cur.get("alert", False)):
        lines.append(f"- ⚠️ **Negative spike alert**: negative share is {cur.neg_z:.1f} standard deviations "
                     f"above the brand's recent normal.")
    shift = aspect_week_shift(df, brand, week)
    if not shift.empty:
        rising = shift[(shift.change >= 2)].head(3)
        if len(rising):
            items = ", ".join(f"{ASPECT_LABEL[a]} ({int(r.this_week)} vs {r.prev_4w_avg:.1f} avg)"
                              for a, r in rising.iterrows())
            lines.append(f"- Complaints rising: {items}.")
        top = shift.this_week.idxmax()
        if shift.this_week.max() > 0:
            lines.append(f"- Most complained-about aspect this week: **{ASPECT_LABEL[top]}** "
                         f"({int(shift.this_week.max())} negative mentions).")
    week_df = df[(df.brand == brand) &
                 (pd.to_datetime(df.published_at).dt.tz_localize(None).dt.to_period("W-SUN").dt.start_time == week)]
    ex = explode_aspects(week_df)
    pos = ex[ex.aspect_sentiment == "positive"].aspect.value_counts()
    if len(pos):
        lines.append(f"- Most praised: **{ASPECT_LABEL[pos.index[0]]}** ({int(pos.iloc[0])} positive mentions).")
    worst = week_df[week_df.sentiment == "negative"]
    if len(worst):
        sample = worst.sort_values("likes", ascending=False).iloc[0].text if "likes" in worst else worst.iloc[0].text
        lines.append(f"- Example negative comment: “{sample}”")
    return "\n".join(lines)
