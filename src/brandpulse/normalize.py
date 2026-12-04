"""Text cleaning for code-mixed Hinglish.

Two layers:
* ``clean`` always runs. It masks things that carry no sentiment and differ in
  every comment (user handles, links) so the model does not memorise them.
* ``normalize`` is optional and is what the ablation study switches on and off.
  It squeezes stretched letters ("bahuttt"), maps common spelling variants
  ("nhi", "nai" -> "nahi") and can turn emojis into words.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import emoji

_URL = re.compile(r"https?\s*:?\s*//\s*(?:t\s*\.?\s*co\s*/\s*)?\S+|www\.\S+|https?://\S+", re.I)
_MENTION = re.compile(r"@\s?\w+(?:\s_\s\w+)*")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([?.!,’'])")
_HASH = re.compile(r"#\s+(\w)")
_WS = re.compile(r"\s+")
_REPEAT = re.compile(r"(\w)\1{2,}")  # same letter 3+ times
_REPEAT_PUNCT = re.compile(r"([!?.])\1{1,}")
_TOKEN = re.compile(r"@user|\w+|[^\w\s]", re.UNICODE)

# Spelling variants seen in Romanised Hindi. Keys are variants, values the
# form we map them to. Only unambiguous words are listed: "me" is left alone
# because it is also an English word.
VARIANTS: dict[str, str] = {}
_GROUPS = {
    "nahi": ["nai", "nhi", "nahin", "nahee", "nahiii", "nhii", "ni", "nahii"],
    "hai": ["hy", "haii", "hain", "hei"],
    "kya": ["kia", "kyaa", "kyaaa"],
    "kyun": ["kyu", "kyon", "kiu", "kyunki"],
    "bahut": ["bhut", "bohot", "bahot", "bohat", "bhot", "bahutt", "boht", "bht"],
    "accha": ["acha", "achha", "achcha", "acchha", "accha", "achaa", "acchaa", "achhaa"],
    "theek": ["thik", "thk", "theekk", "thiik"],
    "kar": ["kr", "krr"],
    "karna": ["krna"],
    "karo": ["kro"],
    "raha": ["rha"],
    "rahi": ["rhi"],
    "rahe": ["rhe"],
    "gaya": ["gya", "gyaa"],
    "gayi": ["gyi", "gai", "gayee"],
    "kuch": ["kuchh", "kch", "kuj"],
    "abhi": ["abi", "abhii"],
    "yaar": ["yar", "yr", "yaaar"],
    "bhai": ["bhaii", "bhaiii", "bhia"],
    "paisa": ["pesa", "paisaa"],
    "paise": ["pese", "paisee", "pesse"],
    "bakwas": ["bakwaas", "bkwas", "bakvas"],
    "bekar": ["bekaar", "bekr"],
    "zabardast": ["jabardast", "zabrdast", "jbrdst"],
    "please": ["pls", "plz", "plzz", "plss", "pleaseee"],
    "thanks": ["thx", "thnx", "thanku", "thnks", "tnx"],
    "you": ["u"],
    "your": ["ur"],
    "very": ["vry"],
    "good": ["gud", "gd"],
    "bilkul": ["bilkool", "bilkl"],
    "mujhe": ["mujhy", "mjhe"],
    "tha": ["thaa"],
    "sab": ["sb"],
    "hoga": ["hga"],
    "kab": ["kb"],
    "jab": ["jb"],
    "tab": ["tb"],
    "delivery": ["dilevery", "delivry", "delievery", "delevery"],
    "product": ["prodct", "prduct"],
    "quality": ["qualty", "qulity", "quality"],
    "refund": ["refnd", "rifund"],
}
for canon, forms in _GROUPS.items():
    for form in forms:
        VARIANTS[form] = canon


def clean(text: str) -> str:
    """Mask links and handles, rejoin punctuation split by the tokenizer."""
    text = str(text)
    text = _URL.sub(" ", text)
    text = _MENTION.sub(" @user ", text)
    text = _HASH.sub(r"#\1", text)
    text = text.replace("…", " ")
    text = _SPACE_BEFORE_PUNCT.sub(r"\1", text)
    text = _WS.sub(" ", text).strip()
    return text


def squeeze_repeats(text: str) -> str:
    """'bahuttt' -> 'bahutt', 'sooooo' -> 'soo', '!!!!' -> '!'.

    Two letters are kept, not one, because many real words have double letters
    ("good", "accha"). The variant table then maps leftovers like 'bahutt'.
    """
    text = _REPEAT.sub(r"\1\1", text)
    return _REPEAT_PUNCT.sub(r"\1", text)


def map_variants(text: str) -> str:
    out = []
    for tok in text.split(" "):
        low = tok.lower()
        out.append(VARIANTS.get(low, tok))
    return " ".join(out)


def emoji_to_words(text: str) -> str:
    """'😡' -> ' emoji_enraged_face '. Turns a symbol the tokenizer may not
    know into English words that pretrained models already understand."""
    converted = emoji.demojize(text, delimiters=(" emoji_", " "))
    return _WS.sub(" ", converted).strip()


@dataclass(frozen=True)
class NormConfig:
    lowercase: bool = True
    repeats: bool = True
    variants: bool = True
    emojis: bool = True


NO_NORM = NormConfig(lowercase=False, repeats=False, variants=False, emojis=False)
FULL_NORM = NormConfig()


def normalize(text: str, cfg: NormConfig = FULL_NORM) -> str:
    text = clean(text)
    if cfg.emojis:
        text = emoji_to_words(text)
    if cfg.lowercase:
        text = text.lower()
    if cfg.repeats:
        text = squeeze_repeats(text)
    if cfg.variants:
        # separate trailing punctuation so "nhi!" is still found
        text = " ".join(_TOKEN.findall(text)) if text else text
        text = map_variants(text)
        text = _SPACE_BEFORE_PUNCT.sub(r"\1", text)
    return _WS.sub(" ", text).strip()
