from brandpulse.data.sentimix import parse_conll

SAMPLE = """meta\t1\tpositive
@\tO
abc\tEng
Bahut\tHin
accha\tHin
product\tEng

meta\t2\tnegative
Bakwas\tHin
service\tEng
"""


def test_parse_conll(tmp_path):
    p = tmp_path / "s.txt"
    p.write_text(SAMPLE, encoding="utf-8")
    df = parse_conll(p)
    assert list(df.uid) == ["1", "2"]
    assert list(df.label) == ["positive", "negative"]
    assert df.loc[0, "text"].startswith("@user")
    assert "Bahut accha product" in df.loc[0, "text"]
    # 2 Hindi words out of 4 language-tagged words (the "@" is tagged O)
    assert abs(df.loc[0, "hindi_share"] - 0.5) < 1e-9


def test_unlabelled_rows_have_no_label(tmp_path):
    p = tmp_path / "s.txt"
    p.write_text("meta\t9\nhello\tEng\n", encoding="utf-8")
    df = parse_conll(p)
    assert df.loc[0, "label"] is None
