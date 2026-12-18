"""Language metadata used throughout the experiments.

Codes are the AfriMGSM configuration names. Each language records:
  name       English name, used in language-identification options
  tag_name   name used in the language-tag prompt condition
  nllb       NLLB-200 / FLORES+ code (None if NLLB-200 does not cover it)
  glotlid    GlotLID labels accepted as a correct identification of the source text
  xlmr       whether XLM-R (and therefore COMET-22) covers the language
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class Language:
    code: str
    name: str
    tag_name: str
    nllb: Optional[str]
    glotlid: Tuple[str, ...]
    xlmr: bool
    script: str


LANGUAGES: Dict[str, Language] = {
    lang.code: lang
    for lang in [
        Language("eng", "English", "English", "eng_Latn", ("eng_Latn",), True, "Latn"),
        Language("fra", "French", "French", "fra_Latn", ("fra_Latn",), True, "Latn"),
        Language("amh", "Amharic", "Amharic", "amh_Ethi", ("amh_Ethi",), True, "Ethi"),
        Language("ewe", "Ewe", "Ewe", "ewe_Latn", ("ewe_Latn",), False, "Latn"),
        Language("hau", "Hausa", "Hausa", "hau_Latn", ("hau_Latn",), True, "Latn"),
        Language("ibo", "Igbo", "Igbo", "ibo_Latn", ("ibo_Latn",), False, "Latn"),
        Language("kin", "Kinyarwanda", "Kinyarwanda", "kin_Latn", ("kin_Latn",), False, "Latn"),
        Language("lin", "Lingala", "Lingala", "lin_Latn", ("lin_Latn",), False, "Latn"),
        Language("lug", "Luganda", "Luganda", "lug_Latn", ("lug_Latn",), False, "Latn"),
        Language("orm", "Oromo", "Afaan Oromo", "gaz_Latn", ("gaz_Latn", "orm_Latn", "hae_Latn"), True, "Latn"),
        Language("sna", "Shona", "Shona", "sna_Latn", ("sna_Latn",), False, "Latn"),
        Language("sot", "Sesotho", "Sesotho", "sot_Latn", ("sot_Latn",), False, "Latn"),
        Language("swa", "Swahili", "Swahili", "swh_Latn", ("swh_Latn", "swa_Latn"), True, "Latn"),
        Language("twi", "Twi", "Twi", "twi_Latn", ("twi_Latn", "aka_Latn"), False, "Latn"),
        Language("vai", "Vai", "Vai", None, ("vai_Vaii",), False, "Vaii"),
        Language("wol", "Wolof", "Wolof", "wol_Latn", ("wol_Latn",), False, "Latn"),
        Language("xho", "Xhosa", "Xhosa", "xho_Latn", ("xho_Latn",), True, "Latn"),
        Language("yor", "Yoruba", "Yoruba", "yor_Latn", ("yor_Latn",), False, "Latn"),
        Language("zul", "Zulu", "Zulu", "zul_Latn", ("zul_Latn",), False, "Latn"),
    ]
}

AFRIMGSM_CODES: List[str] = list(LANGUAGES)

# Languages offered as options in the forced-choice identification probe: every
# AfriMGSM language plus regional and high-resource distractors.
LID_DISTRACTORS: Dict[str, str] = {
    "tir": "Tigrinya",
    "som": "Somali",
    "ara": "Arabic",
    "por": "Portuguese",
}
LID_OPTIONS: Dict[str, str] = {**{c: l.name for c, l in LANGUAGES.items()}, **LID_DISTRACTORS}

# Free-text answers are mapped to codes with these patterns (matched case-insensitively,
# earliest match wins).
_ALIASES: Dict[str, List[str]] = {
    "amh": [r"amharic", r"amharigna", r"amarigna"],
    "orm": [r"afaan oromo+", r"afan oromo+", r"oromiffa", r"oromo"],
    "hau": [r"hausa"],
    "swa": [r"kiswahili", r"swahili"],
    "yor": [r"yor[uù]b[aá]"],
    "ibo": [r"igbo"],
    "zul": [r"isizulu", r"zulu"],
    "xho": [r"isixhosa", r"xhosa"],
    "sna": [r"shona"],
    "sot": [r"sesotho", r"sotho"],
    "kin": [r"kinyarwanda"],
    "lug": [r"luganda", r"ganda"],
    "lin": [r"lingala"],
    "twi": [r"twi", r"akan"],
    "ewe": [r"ewe"],
    "wol": [r"wolof"],
    "vai": [r"vai"],
    "eng": [r"english"],
    "fra": [r"french", r"fran[cç]ais"],
    "tir": [r"tigrinya", r"tigrigna"],
    "som": [r"somali"],
    "ara": [r"arabic"],
    "por": [r"portuguese"],
}
_ALIAS_RE = [(code, re.compile(r"\b" + pat + r"\b", re.IGNORECASE)) for code, pats in _ALIASES.items() for pat in pats]


def parse_language_name(text: str) -> Optional[str]:
    """Map a free-text language name to a code; None if no known name appears."""
    best: Optional[Tuple[int, str]] = None
    for code, rx in _ALIAS_RE:
        m = rx.search(text or "")
        if m and (best is None or m.start() < best[0]):
            best = (m.start(), code)
    return best[1] if best else None


def get(code: str) -> Language:
    try:
        return LANGUAGES[code]
    except KeyError as exc:
        raise KeyError(f"Unknown language code {code!r}. Known: {AFRIMGSM_CODES}") from exc
