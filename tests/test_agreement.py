from brandpulse.agreement import agreement


def test_perfect_agreement():
    pre = [{"id": "a", "sentiment": "negative", "aspects": {"delivery": "negative"}},
           {"id": "b", "sentiment": "positive", "aspects": {}}]
    res = agreement(pre, [dict(r) for r in pre])
    assert res["n"] == 2
    assert res["sentiment_agreement"] == 1.0
    assert res["sentiment_kappa"] == 1.0
    assert res["aspect_micro_f1"] == 1.0


def test_partial_agreement():
    pre = [{"id": "a", "sentiment": "negative", "aspects": {"delivery": "negative", "price": "negative"}},
           {"id": "b", "sentiment": "positive", "aspects": {}}]
    human = [{"id": "a", "sentiment": "negative", "aspects": {"delivery": "positive"}},
             {"id": "b", "sentiment": "neutral", "aspects": {}},
             {"id": "zzz", "sentiment": "neutral", "aspects": {}}]  # unknown id is ignored
    res = agreement(pre, human)
    assert res["n"] == 2
    assert res["sentiment_agreement"] == 0.5
    # human tagged 1 aspect, pre-label tagged 2 incl. that one -> P=0.5 R=1 F1=2/3
    assert abs(res["aspect_micro_f1"] - 2 / 3) < 1e-9
    assert res["aspect_sentiment_agreement"] == 0.0


def test_no_overlap():
    assert agreement([], [{"id": "x", "sentiment": "neutral", "aspects": {}}]) == {"n": 0}
