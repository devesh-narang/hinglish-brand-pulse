import pickle

import pytest

from brandpulse.config import ASPECTS, MODELS
from brandpulse.predict import BrandPulse, sarcasm_flag


@pytest.mark.parametrize("text", [
    "wow super fast delivery, sirf 12 din lage 🙃",
    "wah kya quality hai, ek din me hi kharab 🙂",
    "Great product! Lasted a whole 3 weeks 😊",
])
def test_sarcasm_flag_catches_praise_plus_complaint(text):
    assert sarcasm_flag(text)


@pytest.mark.parametrize("text", [
    "Delivery 20 min me aa gaya, garam bhi tha 🔥",
    "Airdopes ka bass zabardast hai",
    "Refund 15 din se pending hai",
])
def test_sarcasm_flag_ignores_plain_comments(text):
    assert not sarcasm_flag(text)


needs_tfidf = pytest.mark.skipif(
    not ((MODELS / "aspects_tfidf.pkl").exists() and
         ((MODELS / "baseline_domain.pkl").exists() or (MODELS / "baseline.pkl").exists())),
    reason="TF-IDF models not trained yet",
)


@needs_tfidf
def test_tfidf_pipeline_end_to_end():
    bp = BrandPulse(prefer_transformers=False)
    preds = bp.predict(["Delivery 2 ghante late aur refund bhi nahi mila 😡", "Bass zabardast hai 🔥"])
    assert len(preds) == 2
    p = preds[0]
    assert p.sentiment in {"negative", "neutral", "positive"}
    assert abs(sum(p.sentiment_probs.values()) - 1) < 1e-6
    assert set(p.aspect_probs) == set(ASPECTS)
    assert all(s in {"negative", "neutral", "positive"} for s in p.aspects.values())
    assert p.sentiment == "negative" and "delivery" in p.aspects
