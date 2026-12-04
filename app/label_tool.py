"""Labeling tool: hand-check the 200 gold comments.

Run:  streamlit run app/label_tool.py

* Blind mode (default): the pre-label is hidden, so you label first. This is
  what makes the agreement number honest: if you saw the pre-label, you would
  tend to just accept it (anchoring bias).
* Review mode: shows the pre-label next to yours after you save.

Your labels are saved after every comment to data/labeled/gold_human.jsonl,
so you can stop and continue later. Then run
    python -m brandpulse.agreement
to get agreement numbers for the README.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from brandpulse.analytics import ASPECT_LABEL  # noqa: E402
from brandpulse.config import ASPECTS  # noqa: E402
from brandpulse.data.labels import load_labeled, split_gold  # noqa: E402

OUT = ROOT / "data" / "labeled" / "gold_human.jsonl"
SENTS = ["negative", "neutral", "positive"]

st.set_page_config(page_title="Gold labeling", page_icon="🏷️", layout="centered")


@st.cache_data
def gold():
    _, g = split_gold(load_labeled())
    return g.to_dict("records")


def load_done() -> dict:
    if not OUT.exists():
        return {}
    done = {}
    for line in OUT.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            done[r["id"]] = r
    return done


def save(rec: dict):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = load_done()
    done[rec["id"]] = rec
    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in done.values()) + "\n", encoding="utf-8")


items = gold()
done = load_done()
st.title("🏷️ Gold labeling")
st.progress(len(done) / len(items), text=f"{len(done)} / {len(items)} labelled")
blind = st.toggle("Blind mode (hide pre-labels)", value=True)
with st.expander("Labeling guide (short)"):
    st.markdown((ROOT / "docs" / "labeling_guide.md").read_text(encoding="utf-8"))

todo = [i for i, r in enumerate(items) if r["id"] not in done]
jump = st.number_input("Go to comment #", 1, len(items), (todo[0] + 1) if todo else 1) - 1
item = items[int(jump)]
prev = done.get(item["id"])

st.markdown(f"#### #{int(jump) + 1} · {item['brand']}")
st.markdown(f"> {item['text']}")

with st.form(key=f"f-{item['id']}"):
    default_sent = prev["sentiment"] if prev else "neutral"
    sentiment = st.radio("Overall sentiment", SENTS, index=SENTS.index(default_sent), horizontal=True)
    st.write("Aspects and their sentiment (leave 'not mentioned' if absent)")
    aspects = {}
    for a in ASPECTS:
        opts = ["not mentioned"] + SENTS
        cur = prev["aspects"].get(a, "not mentioned") if prev else "not mentioned"
        v = st.radio(ASPECT_LABEL[a], opts, index=opts.index(cur), horizontal=True, key=f"{item['id']}-{a}")
        if v != "not mentioned":
            aspects[a] = v
    unsure = st.checkbox("Unsure", value=bool(prev and prev.get("unsure")))
    if st.form_submit_button("Save and next", type="primary"):
        save({"id": item["id"], "brand": item["brand"], "text": item["text"], "sentiment": sentiment,
              "aspects": aspects, "unsure": unsure, "saw_prelabel": not blind})
        st.rerun()

if not blind or prev:
    st.caption("Pre-label (Claude)")
    st.json({"sentiment": item["sentiment"], "aspects": item["aspects"]})
