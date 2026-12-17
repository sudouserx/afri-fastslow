"""Answer extraction for AfriMGSM-style numeric answers.

Order of preference:
  1. content of the LAST \\boxed{...} in the answer text
  2. last number in the answer text (the part after </think>)

Non-ASCII decimal digits (e.g. Arabic-Indic, full-width) are normalised to ASCII.
Ge'ez numerals (፩፪፫...) are NOT decimal digits and are not parsed; they are rare
in model output, but check `parse_method == "none"` rows during error analysis.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Optional, Tuple

THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
_SPECIAL_TOKENS = ("<|im_end|>", "<|endoftext|>", "<|im_start|>")

# Grouped thousands (1,234,567 / 1 234 with nbsp or thin space) first, then plain numbers.
_NUM_RE = re.compile(
    r"-?\d{1,3}(?:[,\u00a0\u202f]\d{3})+(?:\.\d+)?"
    r"|-?\d+(?:\.\d+)?"
)


def normalize_digits(text: str) -> str:
    """Map any Unicode decimal digit to its ASCII equivalent."""
    out = []
    for ch in text:
        if ch.isdigit() and not ("0" <= ch <= "9"):
            try:
                out.append(str(unicodedata.decimal(ch)))
                continue
            except (TypeError, ValueError):
                pass
        out.append(ch)
    return "".join(out)


def strip_special(text: str) -> str:
    for tok in _SPECIAL_TOKENS:
        text = text.replace(tok, "")
    return text


def split_thinking(text: str) -> Tuple[str, str, bool]:
    """Return (thinking_text, answer_text, closed).

    `closed` is False when a thinking block was opened but never closed
    (typically a truncated generation) - the answer text is then empty.
    """
    text = strip_special(text)
    if THINK_CLOSE in text:
        thinking, answer = text.rsplit(THINK_CLOSE, 1)
        thinking = thinking.replace(THINK_OPEN, "").strip()
        return thinking, answer.strip(), True
    if THINK_OPEN in text:
        return text.replace(THINK_OPEN, "").strip(), "", False
    return "", text.strip(), True


def last_boxed(text: str) -> Optional[str]:
    """Content of the last \\boxed{...}, with nested braces handled."""
    idx = text.rfind("\\boxed")
    while idx != -1:
        j = idx + len("\\boxed")
        while j < len(text) and text[j].isspace():
            j += 1
        if j < len(text) and text[j] == "{":
            depth, k = 0, j
            while k < len(text):
                if text[k] == "{":
                    depth += 1
                elif text[k] == "}":
                    depth -= 1
                    if depth == 0:
                        return text[j + 1 : k]
                k += 1
            return text[j + 1 :]  # unbalanced: take the rest
        idx = text.rfind("\\boxed", 0, idx)
    return None


def _to_float(num: str) -> Optional[float]:
    num = num.replace(",", "").replace("\u00a0", "").replace("\u202f", "").replace(" ", "")
    try:
        return float(num)
    except ValueError:
        return None


def last_number(text: str) -> Optional[float]:
    matches = _NUM_RE.findall(normalize_digits(text))
    for m in reversed(matches):
        val = _to_float(m)
        if val is not None:
            return val
    return None


def extract_answer(answer_text: str) -> Tuple[Optional[float], str]:
    """Return (value, method) where method is 'boxed', 'last_number' or 'none'."""
    boxed = last_boxed(answer_text)
    if boxed is not None:
        # Inside a box, plain spaces can be thousands separators ("1 000").
        cleaned = normalize_digits(boxed)
        cleaned = re.sub(r"(?<=\d) (?=\d{3}\b)", "", cleaned)
        val = last_number(cleaned)
        if val is not None:
            return val, "boxed"
    val = last_number(answer_text)
    if val is not None:
        return val, "last_number"
    return None, "none"


def is_correct(pred: Optional[float], gold: Optional[float]) -> bool:
    if pred is None or gold is None:
        return False
    return abs(pred - gold) <= 1e-6 * max(1.0, abs(gold))
