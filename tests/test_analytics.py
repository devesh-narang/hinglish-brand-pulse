import numpy as np
import pandas as pd
import pytest

from brandpulse.analytics import (
    aspect_breakdown,
    aspect_spike_alerts,
    explode_aspects,
    rolling_zscore,
    spike_alerts,
    weekly_report,
    weekly_sentiment,
)


def make_df(weeks=10, per_week=20, spike_week=8, seed=0):
    """Brand A: steady ~20% negative, then one week of mostly delivery complaints."""
    rng = np.random.default_rng(seed)
    rows = []
    start = pd.Timestamp("2026-01-05", tz="UTC")  # Monday
    for w in range(weeks):
        for i in range(per_week):
            spike = w == spike_week and i < 14
            neg = spike or rng.random() < 0.2
            rows.append({
                "brand": "A",
                "published_at": start + pd.Timedelta(days=7 * w + i % 7, hours=1),
                "text": f"c{w}-{i}",
                "sentiment": "negative" if neg else "positive",
                "aspects": {"delivery": "negative"} if spike else ({"price": "positive"} if not neg else {}),
                "likes": i,
            })
    return pd.DataFrame(rows)


def test_weekly_sentiment_shares_sum_to_one():
    w = weekly_sentiment(make_df())
    total = w[["negative_share", "neutral_share", "positive_share"]].sum(axis=1)
    assert np.allclose(total, 1.0)
    assert (w.volume == 20).all()
    assert w.net_sentiment.between(-1, 1).all()


def test_rolling_zscore_uses_only_past_weeks():
    s = pd.Series([1.0, 1.0, 1.0, 1.0, 1.0, 10.0])
    z = rolling_zscore(s, window=5, min_periods=3, min_std=0.5)
    # baseline is the five 1.0 values, not including the 10 itself
    assert z.iloc[-1] == pytest.approx((10 - 1) / 0.5)
    assert np.isnan(z.iloc[0])


def test_spike_alert_fires_on_planted_week_only():
    df = make_df()
    alerts = spike_alerts(weekly_sentiment(df), min_volume=10)
    flagged = alerts[alerts.alert].week.tolist()
    assert flagged == [pd.Timestamp("2026-01-05") + pd.Timedelta(weeks=8)]


def test_no_alert_when_volume_too_low():
    df = make_df(per_week=8)
    alerts = spike_alerts(weekly_sentiment(df), min_volume=15)
    assert not alerts.alert.any()


def test_aspect_alert_names_the_aspect():
    a = aspect_spike_alerts(make_df())
    hits = a[a.alert]
    assert set(hits.aspect) == {"delivery"}


def test_explode_and_breakdown():
    df = pd.DataFrame([
        {"brand": "A", "published_at": pd.Timestamp("2026-01-05", tz="UTC"), "text": "x",
         "sentiment": "negative", "aspects": {"delivery": "negative", "price": "positive"}, "likes": 0},
        {"brand": "A", "published_at": pd.Timestamp("2026-01-06", tz="UTC"), "text": "y",
         "sentiment": "neutral", "aspects": {}, "likes": 0},
    ])
    assert len(explode_aspects(df)) == 2
    b = aspect_breakdown(df).set_index("aspect")
    assert b.loc["delivery", "negative_share"] == 1.0
    assert b.loc["price", "mention_share"] == 0.5


def test_weekly_report_mentions_alert_and_aspect():
    df = make_df()
    alerts = spike_alerts(weekly_sentiment(df), min_volume=10)
    week = pd.Timestamp("2026-01-05") + pd.Timedelta(weeks=8)
    text = weekly_report(df, alerts, "A", week)
    assert "Negative spike alert" in text
    assert "Delivery" in text
