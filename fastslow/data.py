"""Dataset loading.

AfriMGSM (``masakhane/afrimgsm``, Apache-2.0) provides 250 test items per language. Items
are translations of the same English MGSM problems, so row ``i`` is the same problem in
every language; the row index is used as the item id. FLORES+ sentences are used only for
the language-identification control and require accepting the dataset terms on the Hub.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from typing import Any, Dict, List, Optional

from . import languages as L


def _gold(row: Dict[str, Any]) -> Optional[float]:
    for key in ("answer_number", "answer"):
        val = row.get(key)
        if val is None:
            continue
        try:
            return float(str(val).replace(",", "").strip())
        except ValueError:
            continue
    return None


@lru_cache(maxsize=64)
def _load_rows(name: str, split: str, lang: str, local_path: Optional[str]) -> tuple:
    if local_path:
        with open(os.path.join(local_path, f"{lang}.jsonl"), encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
    else:
        from datasets import load_dataset

        rows = list(load_dataset(name, lang, split=split))
    return tuple(rows)


def load_items(dataset: Dict[str, Any], lang: str, limit: Optional[int] = None,
               first: Optional[int] = None) -> List[Dict[str, Any]]:
    """Items of one language: dicts with lang, id, question, gold."""
    L.get(lang)
    rows = _load_rows(dataset["name"], dataset.get("split", "test"), lang, dataset.get("local_path"))
    items = [{"lang": lang, "id": i, "question": r["question"], "gold": _gold(r)} for i, r in enumerate(rows)]
    n = min(x for x in (limit, first, len(items)) if x is not None)
    return items[:n]


def english_reference(dataset: Dict[str, Any]) -> Dict[int, Dict[str, Any]]:
    """English items keyed by id (the reference for translation-based measures)."""
    return {it["id"]: it for it in load_items(dataset, "eng")}


def load_flores(flores: Dict[str, Any], lang: str, n: int) -> List[Dict[str, Any]]:
    """The first ``n`` FLORES+ sentences for a language (empty list if unavailable)."""
    code = L.get(lang).nllb
    if not code:
        return []
    if flores.get("local_path"):
        path = os.path.join(flores["local_path"], f"{lang}.jsonl")
        if not os.path.exists(path):
            return []
        with open(path, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
    else:
        from datasets import load_dataset

        try:
            ds = load_dataset(flores.get("name", "openlanguagedata/flores_plus"), code,
                              split=flores.get("split", "devtest"))
        except Exception as exc:  # gated dataset not accepted, or config missing
            print(f"[flores] {lang}: unavailable ({type(exc).__name__}); skipping")
            return []
        rows = list(ds)
    out = []
    for i, r in enumerate(rows[:n]):
        text = r.get("text") or r.get("sentence") or ""
        out.append({"lang": lang, "id": i, "text": text})
    return out
