"""Input conditions: how the question shown to the model is constructed.

Every condition changes one property of the input and keeps the item, model and decoding
fixed, so that conditions can be compared item by item.

  native        the AfriMGSM question
  tag_correct   a sentence naming the question's language, then the question
  tag_placebo   a sentence of the same form that names no language, then the question
  tag_wrong     a sentence naming a wrong language (rule in ``derived.wrong_tag``)
  numbers       only the numbers of the question, in order
  shuffled      the question's words in a fixed random order
  orthography   Yoruba without tone marks; Hausa hooked letters as plain letters
  nllb          the NLLB-200 English translation of the question
  selftrans     the model's own English translation (comprehension probe output)
  english       the human English question (reference condition)
"""
from __future__ import annotations

import hashlib
import random
import unicodedata
from typing import Dict, Optional

from .parse import number_strings

PLACEBO_SENTENCE = "The following question is written in a natural language."
TAG_TEMPLATE = "The following question is written in {name}."

# Yoruba tone marks: grave, acute, macron. The dot below (U+0323) and vertical line below
# (U+0329) mark vowel quality and are kept.
_YOR_TONES = {"\u0300", "\u0301", "\u0304"}
_HAUSA_HOOKS = str.maketrans({"ɓ": "b", "Ɓ": "B", "ɗ": "d", "Ɗ": "D", "ƙ": "k", "Ƙ": "K", "ƴ": "y", "Ƴ": "Y"})

CONDITIONS = ("native", "tag_correct", "tag_placebo", "tag_wrong", "numbers", "shuffled",
              "orthography", "nllb", "selftrans", "english")


def strip_yoruba_tones(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    return unicodedata.normalize("NFC", "".join(c for c in decomposed if c not in _YOR_TONES))


def plain_hausa_letters(text: str) -> str:
    return text.translate(_HAUSA_HOOKS)


def normalize_orthography(text: str, lang: str) -> str:
    if lang == "yor":
        return strip_yoruba_tones(text)
    if lang == "hau":
        return plain_hausa_letters(text)
    raise ValueError(f"No orthography normalisation defined for {lang!r}")


def numbers_only(text: str) -> str:
    return " ".join(number_strings(text))


def _rng(seed: int, *keys) -> random.Random:
    h = hashlib.sha256(":".join(map(str, (seed,) + keys)).encode()).hexdigest()
    return random.Random(int(h[:16], 16))


def shuffle_words(text: str, seed: int, lang: str, item_id: int) -> str:
    words = text.split()
    _rng(seed, "shuffle", lang, item_id).shuffle(words)
    return " ".join(words)


def build_question(condition: str, item: Dict, *, seed: int = 0, tag_name: Optional[str] = None,
                   translation: Optional[str] = None, english: Optional[str] = None) -> Dict[str, str]:
    """Return {'preamble', 'question'} for an item under a condition.

    ``preamble`` is an optional sentence placed between the instruction and the question.
    """
    q, lang, iid = item["question"], item["lang"], item["id"]
    if condition == "native":
        return {"preamble": "", "question": q}
    if condition == "tag_correct" or condition == "tag_wrong":
        if not tag_name:
            raise ValueError(f"{condition} requires a language name")
        return {"preamble": TAG_TEMPLATE.format(name=tag_name), "question": q}
    if condition == "tag_placebo":
        return {"preamble": PLACEBO_SENTENCE, "question": q}
    if condition == "numbers":
        return {"preamble": "", "question": numbers_only(q)}
    if condition == "shuffled":
        return {"preamble": "", "question": shuffle_words(q, seed, lang, iid)}
    if condition == "orthography":
        return {"preamble": "", "question": normalize_orthography(q, lang)}
    if condition in ("nllb", "selftrans"):
        if translation is None:
            raise ValueError(f"{condition} requires a translation for {lang}/{iid}")
        return {"preamble": "", "question": translation}
    if condition == "english":
        if english is None:
            raise ValueError("english requires the English reference question")
        return {"preamble": "", "question": english}
    raise ValueError(f"Unknown condition {condition!r}; expected one of {CONDITIONS}")
