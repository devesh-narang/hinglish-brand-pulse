"""Hinglish Brand Pulse: Streamlit demo.

Run:  streamlit run app/app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from brandpulse.analytics import (  # noqa: E402
    ASPECT_LABEL,
    aspect_breakdown,
    aspect_spike_alerts,
    spike_alerts,
    top_negative,
    weekly_report,
    weekly_sentiment,
)
from brandpulse.config import ASPECTS  # noqa: E402

st.set_page_config(page_title="Hinglish Brand Pulse", page_icon="📈", layout="wide")

COLORS = {"negative": "#d1495b", "neutral": "#9aa5b1", "positive": "#2e8b57"}
REAL = ROOT / "data" / "processed" / "scored_youtube.parquet"
DEMO = ROOT / "app" / "demo" / "scored_demo.parquet"
RESULTS = ROOT / "reports" / "results"


@st.cache_data
def load_scored() -> tuple[pd.DataFrame, bool]:
    path, simulated = (REAL, False) if REAL.exists() else (DEMO, True)
    df = pd.read_parquet(path)
    df["aspects"] = df["aspects"].map(lambda s: json.loads(s) if isinstance(s, str) else (s or {}))
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True)
    if "likes" not in df:
        df["likes"] = 0
    return df, simulated


@st.cache_resource
def load_model():
    from brandpulse.predict import BrandPulse

    try:
        return BrandPulse()
    except Exception:  # transformer weights missing on this machine/Space
        return BrandPulse(prefer_transformers=False)


@st.cache_data
def load_results() -> dict:
    out = {}
    for p in RESULTS.glob("*_test.json"):
        out[p.stem.removesuffix("_test")] = json.loads(p.read_text(encoding="utf-8"))
    asp = RESULTS / "aspects.json"
    if asp.exists():
        out["_aspects"] = json.loads(asp.read_text(encoding="utf-8"))
    return out


df, simulated = load_scored()
weekly = spike_alerts(weekly_sentiment(df))
asp_alerts = aspect_spike_alerts(df)
brands = sorted(df.brand.unique(), key=str.lower)

# ------------------------------------------------------------------- header
st.title("📈 Hinglish Brand Pulse")
st.caption("Aspect-based sentiment for Indian brand comments in Hinglish, English and Hindi. "
           "Every number on this page comes from model predictions, not from hand labels.")
if simulated:
    st.warning("**Simulated demo data.** The comments are synthetic (written to resemble Indian brand "
               "comments) and the dates are simulated, with three planted incidents for the alerts to find. "
               "Run the YouTube collector with your own API key to see real data.", icon="🧪")

tab_brand, tab_compare, tab_try, tab_report, tab_models = st.tabs(
    ["Brand dashboard", "Compare brands", "Try a comment", "Weekly report", "Model results"])

# ------------------------------------------------------------ brand dashboard
with tab_brand:
    brand = st.selectbox("Brand", brands, index=brands.index("Swiggy") if "Swiggy" in brands else 0)
    b = df[df.brand == brand]
    w = weekly[weekly.brand == brand].sort_values("week")
    last = w.iloc[-1]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Comments analysed", f"{len(b):,}")
    c2.metric("Net sentiment (latest week)", f"{last.net_sentiment:+.2f}",
              f"{last.net_sentiment - w.iloc[-2].net_sentiment:+.2f}" if len(w) > 1 else None)
    c3.metric("Negative share (latest week)", f"{last.negative_share:.0%}")
    c4.metric("Alerts in period", int(w.alert.sum() + asp_alerts[(asp_alerts.brand == brand)].alert.sum()))

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Sentiment trend by week")
        fig = go.Figure()
        for s in ("positive", "neutral", "negative"):
            fig.add_bar(x=w.week, y=w[f"{s}_share"], name=s, marker_color=COLORS[s])
        fig.add_scatter(x=w.week, y=w.net_sentiment, name="net sentiment", yaxis="y2",
                        mode="lines+markers", line=dict(color="#1f2937", width=2))
        for _, r in w[w.alert].iterrows():
            fig.add_vline(x=r.week, line_dash="dot", line_color=COLORS["negative"])
            fig.add_annotation(x=r.week, y=1.04, yref="paper", text="⚠ spike", showarrow=False,
                               font=dict(color=COLORS["negative"]))
        fig.update_layout(barmode="stack", height=380, margin=dict(t=30, b=10),
                          yaxis=dict(title="share of comments", tickformat=".0%"),
                          yaxis2=dict(title="net", overlaying="y", side="right", range=[-1, 1]),
                          legend=dict(orientation="h", y=-0.15))
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.subheader("What people talk about")
        ab = aspect_breakdown(b)
        if not ab.empty:
            ab = ab.sort_values("mentions")
            ab["Aspect"] = ab.aspect.map(ASPECT_LABEL)
            long = ab.melt(id_vars="Aspect", value_vars=["negative", "neutral", "positive"],
                           var_name="sentiment", value_name="comments")
            fig2 = px.bar(long, y="Aspect", x="comments", color="sentiment", orientation="h",
                          color_discrete_map=COLORS, height=380)
            fig2.update_layout(margin=dict(t=30, b=10), legend=dict(orientation="h", y=-0.15), yaxis_title=None)
            st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Spike alerts")
    st.caption("Rolling z-score: this week's negative share (or negative mentions of one aspect) compared "
               "with the previous 6 weeks. An alert needs z ≥ 2.5 overall or z ≥ 3 for an aspect, and enough "
               "comments that week, so tiny weeks cannot trigger it.")
    al_o = w[w.alert][["week", "volume", "negative_share", "neg_z"]].assign(scope="Overall")
    al_a = asp_alerts[(asp_alerts.brand == brand) & asp_alerts.alert].assign(
        scope=lambda x: x.aspect.map(ASPECT_LABEL))
    rows = [f"**{r.week:%d %b %Y}**: overall negative share {r.negative_share:.0%} (z = {r.neg_z:.1f})"
            for r in al_o.itertuples()]
    rows += [f"**{r.week:%d %b %Y}**: {r.scope} complaints {int(r.negatives)} (z = {r.neg_z:.1f})"
             for r in al_a.itertuples()]
    if rows:
        for line in sorted(rows):
            st.error(line, icon="⚠️")
    else:
        st.success("No unusual negative spikes in this period.")

    st.subheader("Top negative comments by aspect")
    aspect_opts = [a for a in ASPECTS if not top_negative(df, brand, a, 1).empty]
    if aspect_opts:
        pick = st.radio("Aspect", aspect_opts, format_func=ASPECT_LABEL.get, horizontal=True)
        for r in top_negative(df, brand, pick, 5).itertuples():
            st.markdown(f"> {r.text}  \n<small>👍 {r.likes} · {r.published_at:%d %b %Y}</small>",
                        unsafe_allow_html=True)

# ------------------------------------------------------------------ compare
with tab_compare:
    c1, c2 = st.columns(2)
    b1 = c1.selectbox("Brand A", brands, index=brands.index("Zomato") if "Zomato" in brands else 0)
    b2 = c2.selectbox("Brand B", brands, index=brands.index("Swiggy") if "Swiggy" in brands else 1)
    pair = weekly[weekly.brand.isin([b1, b2])]
    fig = px.line(pair, x="week", y="net_sentiment", color="brand", markers=True, height=320,
                  labels={"net_sentiment": "net sentiment", "week": ""})
    fig.update_layout(yaxis_range=[-1, 1], margin=dict(t=20))
    st.plotly_chart(fig, use_container_width=True)
    ab = aspect_breakdown(df[df.brand.isin([b1, b2])])
    if not ab.empty:
        ab["Aspect"] = ab.aspect.map(ASPECT_LABEL)
        fig = px.bar(ab, x="Aspect", y="negative_share", color="brand", barmode="group", height=340,
                     labels={"negative_share": "share of mentions that are negative"},
                     hover_data=["mentions"])
        fig.update_layout(yaxis_tickformat=".0%", margin=dict(t=20))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Read with the mention counts (hover): a 100% bar from 2 mentions means little.")

# ---------------------------------------------------------------- try it
with tab_try:
    st.subheader("Paste any comment")
    examples = [
        "Khana accha tha par delivery 1 ghanta late aur support ne kuch nahi kiya 😡",
        "Airdopes ka bass zabardast hai, 1299 me paisa vasool 🔥",
        "wah kya super fast delivery, sirf 2 ghante lage 🙂",
        "Refund 15 din se pending hai, app bhi baar baar crash hota hai",
        "डिलीवरी बहुत जल्दी हुई, पैकिंग भी अच्छी थी",
    ]
    ex = st.selectbox("…or pick an example", ["(type your own)"] + examples)
    text = st.text_area("Comment", value="" if ex == "(type your own)" else ex, height=90)
    if text.strip():
        bp = load_model()
        p = bp.predict([text])[0]
        c1, c2 = st.columns([1, 2])
        with c1:
            st.metric("Overall sentiment", p.sentiment.capitalize(),
                      f"{p.sentiment_probs[p.sentiment]:.0%} confident", delta_color="off")
            if p.sarcasm:
                st.warning("Possible sarcasm: praise words or 🙂/👏 next to a complaint. "
                           "Check this one by hand.", icon="🙃")
            st.caption(f"Models: {', '.join(f'{k}: {v}' for k, v in bp.backend.items())}")
        with c2:
            if p.aspects:
                for a, s in p.aspects.items():
                    st.markdown(f"- **{ASPECT_LABEL[a]}**: "
                                f"<span style='color:{COLORS[s]}'>{s}</span> "
                                f"<small>(aspect prob {p.aspect_probs[a]:.0%})</small>",
                                unsafe_allow_html=True)
            else:
                st.info("No specific aspect detected.")
            probs = pd.DataFrame({"aspect": [ASPECT_LABEL[a] for a in ASPECTS],
                                  "probability": [p.aspect_probs[a] for a in ASPECTS]})
            fig = px.bar(probs, x="probability", y="aspect", orientation="h", height=260, range_x=[0, 1])
            fig.add_vline(x=bp.threshold, line_dash="dot")
            fig.update_layout(margin=dict(t=10, b=10), yaxis_title=None)
            st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------------------- report
with tab_report:
    c1, c2 = st.columns(2)
    rb = c1.selectbox("Brand ", brands, index=brands.index("Swiggy") if "Swiggy" in brands else 0)
    weeks = sorted(weekly[weekly.brand == rb].week.unique(), reverse=True)
    wk = c2.selectbox("Week starting", weeks, format_func=lambda d: pd.Timestamp(d).strftime("%d %b %Y"))
    report = weekly_report(df, weekly, rb, pd.Timestamp(wk))
    st.markdown(report)
    st.download_button("Download report (.md)", report, file_name=f"{rb}_{pd.Timestamp(wk):%Y%m%d}.md")
    st.caption("Built with fixed rules from the model's outputs (counts, shares, z-scores). "
               "No language model writes it, so every sentence can be checked against the dashboard.")

# ---------------------------------------------------------------- models
with tab_models:
    res = load_results()
    rows = []
    for k, v in res.items():
        if k.startswith("_") or "macro_f1" not in v:
            continue
        rows.append({"model": k, "test macro-F1": v["macro_f1"], "accuracy": v["accuracy"],
                     "dev macro-F1": v.get("dev_macro_f1"),
                     "YouTube (out-of-domain) macro-F1": v.get("youtube_ood", {}).get("macro_f1")})
    if rows:
        st.subheader("Overall sentiment: SentiMix Hinglish test set (3,000 tweets)")
        st.dataframe(pd.DataFrame(rows).sort_values("test macro-F1", ascending=False).round(3),
                     hide_index=True, use_container_width=True)
    if "_aspects" in res:
        a = res["_aspects"]
        st.subheader("Aspects: 200 held-out brand comments")
        tbl = [{"detector": k.removeprefix("detector_"), "micro-F1": v["micro_f1"], "macro-F1": v["macro_f1"]}
               for k, v in a.items() if k.startswith("detector_")]
        st.dataframe(pd.DataFrame(tbl).round(3), hide_index=True, use_container_width=True)
    figs = sorted((ROOT / "reports" / "figures").glob("cm_*.png"))
    if figs:
        st.subheader("Confusion matrices")
        cols = st.columns(min(3, len(figs)))
        for i, f in enumerate(figs):
            cols[i % len(cols)].image(str(f), caption=f.stem.removeprefix("cm_"))
