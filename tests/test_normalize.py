from brandpulse.normalize import (
    FULL_NORM,
    NO_NORM,
    NormConfig,
    clean,
    emoji_to_words,
    map_variants,
    normalize,
    squeeze_repeats,
)


def test_clean_masks_mentions_and_links():
    raw = "@ RahulGandhi media ke liye nhi h … https // t . co / HmH8M7PTaK"
    out = clean(raw)
    assert "@user" in out
    assert "http" not in out and "HmH8" not in out


def test_clean_joins_split_handles():
    assert clean("@ Nehr _ who hello").startswith("@user")


def test_squeeze_repeats_keeps_double_letters():
    assert squeeze_repeats("bahuttt") == "bahutt"
    assert squeeze_repeats("good") == "good"
    assert squeeze_repeats("sooooo bad!!!!") == "soo bad!"


def test_variants_map_to_one_form():
    assert map_variants("nhi nai nahin") == "nahi nahi nahi"
    assert map_variants("bhot bohot") == "bahut bahut"


def test_english_me_is_not_touched():
    assert map_variants("tell me") == "tell me"


def test_emoji_to_words():
    assert "emoji_" in emoji_to_words("worst 😡")


def test_full_normalize_end_to_end():
    out = normalize("Delivery bahuttt late hai, product nhi mila!!! 😡", FULL_NORM)
    assert "bahut" in out and "nahi" in out
    assert "emoji_" in out
    assert out == out.lower()


def test_no_norm_only_cleans():
    text = "Bahuttt ACCHA 😍"
    assert normalize(text, NO_NORM) == clean(text)


def test_partial_config():
    out = normalize("NHI yaaaar", NormConfig(lowercase=True, repeats=True, variants=False, emojis=False))
    assert out == "nhi yaar"
