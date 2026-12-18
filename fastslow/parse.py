"""Answer extraction and number handling.

The final answer is read from the last ``\\boxed{...}`` in the answer text (the part after
the reasoning block); if there is none, the last number in the answer text is used.
Fractions in a box are evaluated. Non-ASCII decimal digits are normalised to ASCII.
"""
from __future__ import annotations

import re
import unicodedata
from typing import List, Optional, Tuple

_NUM_RE = re.compile(r"-?\d{1,3}(?:[,\u00a0\u202f]\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?")
_FRAC_RE = re.compile(r"(-?)\s*\\[dt]?frac\s*\{\s*([\d.,]+)\s*\}\s*\{\s*([\d.,]+)\s*\}")
_SPECIAL = ("<|im_end|>", "<|endoftext|>", "<|im_start|>")


def normalize_digits(text: str) -> str:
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
    for tok in _SPECIAL:
        text = text.replace(tok, "")
    return text


def split_reasoning(text: str, think_open: str = "<think>", think_close: str = "</think>") -> Tuple[str, str]:
    """Return (reasoning, answer).

    Text without reasoning tags is all answer. A reasoning block that was opened but never
    closed (truncated) yields no answer, so no number is scored from unfinished reasoning.
    """
    text = strip_special(text)
    if think_close in text:
        reasoning, answer = text.rsplit(think_close, 1)
        return reasoning.replace(think_open, "").strip(), answer.strip()
    if think_open in text:
        return text.replace(think_open, "").strip(), ""
    return "", text.strip()


def last_boxed(text: str) -> Optional[str]:
    idx = text.rfind("\\boxed")
    while idx != -1:
        j = idx + len("\\boxed")
        while j < len(text) and text[j].isspace():
            j += 1
        if j < len(text) and text[j] == "{":
            depth = 0
            for k in range(j, len(text)):
                if text[k] == "{":
                    depth += 1
                elif text[k] == "}":
                    depth -= 1
                    if depth == 0:
                        return text[j + 1 : k]
            return text[j + 1 :]
        idx = text.rfind("\\boxed", 0, idx)
    return None


def _to_float(s: str) -> Optional[float]:
    s = s.replace(",", "").replace("\u00a0", "").replace("\u202f", "").replace(" ", "")
    try:
        return float(s)
    except ValueError:
        return None


def numbers_in(text: str) -> List[float]:
    """All numbers in reading order."""
    vals = [_to_float(m) for m in _NUM_RE.findall(normalize_digits(text or ""))]
    return [v for v in vals if v is not None]


def number_strings(text: str) -> List[str]:
    """Number tokens as written (digits normalised), in reading order."""
    return _NUM_RE.findall(normalize_digits(text or ""))


def last_number(text: str) -> Optional[float]:
    nums = numbers_in(text)
    return nums[-1] if nums else None


def extract_answer(answer_text: str) -> Tuple[Optional[float], str]:
    """Return (value, method), method in {'boxed', 'last_number', 'none'}."""
    boxed = last_boxed(answer_text)
    if boxed is not None:
        b = normalize_digits(boxed)
        frac = _FRAC_RE.search(b)
        if frac:
            num, den = _to_float(frac.group(2)), _to_float(frac.group(3))
            if num is None or not den:
                return None, "boxed"
            return (-1 if frac.group(1) else 1) * num / den, "boxed"
        if re.search(r"\\[dt]?frac", b):
            return None, "boxed"
        b = re.sub(r"(?<=\d) (?=\d{3}\b)", "", b)
        val = last_number(b)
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
