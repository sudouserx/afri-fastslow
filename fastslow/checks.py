"""Automatic checks of the AfriMGSM items (no manual inspection).

For every item in every language:

* ``lid_ok``         GlotLID v3 assigns the source text one of the language's accepted labels
* ``digits_match``   the multiset of numbers equals that of the English item (a mismatch
                     can mean numbers written as words, or a translation error)
* ``length_outlier`` the character-length ratio to the English item lies outside
                     [Q1 - 3 IQR, Q3 + 3 IQR] for that language

Flagged items are kept; analyses are reported with and without them.
"""
from __future__ import annotations

import collections
from typing import Callable, Dict, List, Optional, Tuple

from . import data, languages as L
from .io import ResultPaths, append_jsonl
from .parse import number_strings


def glotlid_predictor(repo: str = "cis-lmu/glotlid", filename: str = "model_v3.bin") -> Callable[[str], Tuple[str, float]]:
    import fasttext
    from huggingface_hub import hf_hub_download

    model = fasttext.load_model(hf_hub_download(repo_id=repo, filename=filename))

    def predict(text: str) -> Tuple[str, float]:
        # The low-level call avoids an incompatibility between fasttext's wrapper and numpy 2.
        prob, label = model.f.predict(text.replace("\n", " "), 1, 0.0, "strict")[0]
        return label.replace("__label__", ""), float(prob)

    return predict


def _quantile(v: List[float], q: float) -> float:
    s = sorted(v)
    k = (len(s) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def run_checks(dataset: Dict, langs: List[str], results_dir: str,
               lid: Optional[Callable[[str], Tuple[str, float]]] = None) -> int:
    lid = lid or glotlid_predictor()
    english = data.english_reference(dataset)
    rows = []
    for lang in langs:
        items = data.load_items(dataset, lang)
        ratios = [len(it["question"]) / max(1, len(english[it["id"]]["question"])) for it in items]
        q1, q3 = _quantile(ratios, 0.25), _quantile(ratios, 0.75)
        lo, hi = q1 - 3 * (q3 - q1), q3 + 3 * (q3 - q1)
        for it, ratio in zip(items, ratios):
            label, prob = lid(it["question"])
            ref = english[it["id"]]["question"]
            digits = collections.Counter(n.replace(",", "") for n in number_strings(it["question"]))
            ref_digits = collections.Counter(n.replace(",", "") for n in number_strings(ref))
            gold_ok = it["gold"] is not None and english[it["id"]]["gold"] is not None and \
                abs(it["gold"] - english[it["id"]]["gold"]) < 1e-6
            rows.append({"lang": lang, "id": it["id"], "glotlid": label, "glotlid_prob": round(prob, 4),
                         "lid_ok": label in L.get(lang).glotlid, "digits_match": digits == ref_digits,
                         "gold_matches_english": gold_ok, "length_ratio": round(ratio, 3),
                         "length_outlier": not (lo <= ratio <= hi)})
    path = ResultPaths(results_dir).checks()
    import os

    if os.path.exists(path):
        os.remove(path)
    return append_jsonl(path, rows)
