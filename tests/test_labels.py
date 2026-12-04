import pytest

from brandpulse.data.labels import format_line, load_labeled, parse_line, split_gold


def test_parse_line():
    rec = parse_line("-|d-,cs-|Order late aur support bekar")
    assert rec == {"text": "Order late aur support bekar", "sentiment": "negative",
                   "aspects": {"delivery": "negative", "customer_service": "negative"}}


def test_parse_line_no_aspect_and_comment_lines():
    assert parse_line("0||First comment")["aspects"] == {}
    assert parse_line("# a comment") is None
    assert parse_line("   ") is None


def test_text_may_contain_pipe():
    assert parse_line("+|q+|bass | treble dono mast")["text"] == "bass | treble dono mast"


def test_bad_labels_raise():
    with pytest.raises(ValueError):
        parse_line("-|zz-|text")
    with pytest.raises(ValueError):
        parse_line("x|q+|text")


def test_round_trip():
    line = "+|pr+,q0|sasta aur theek"
    rec = parse_line(line)
    assert format_line(rec["sentiment"], rec["aspects"], rec["text"]) == line


def test_labelled_files_parse_and_gold_split_is_disjoint():
    df = load_labeled()
    assert len(df) > 500
    train, gold = split_gold(df, n_gold=200)
    assert len(gold) == 200
    assert set(train.id).isdisjoint(gold.id)
    assert gold.brand.value_counts().min() == 40
