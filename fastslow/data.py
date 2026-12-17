"""AfriMGSM loading (https://huggingface.co/datasets/masakhane/afrimgsm, Apache-2.0).

Each language config has 250 test items. The items are translations of the same
English MGSM questions, so row i is the same problem in every language. We use the
row index as the item id and verify alignment through `answer_number`.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

DATASET = "masakhane/afrimgsm"
ALL_LANGS = [
    "eng", "fra", "amh", "ewe", "hau", "ibo", "kin", "lin", "lug", "orm",
    "sna", "sot", "swa", "twi", "vai", "wol", "xho", "yor", "zul",
]
LANG_NAMES = {
    "eng": "English", "fra": "French", "amh": "Amharic", "ewe": "Ewe", "hau": "Hausa",
    "ibo": "Igbo", "kin": "Kinyarwanda", "lin": "Lingala", "lug": "Luganda",
    "orm": "Oromo", "sna": "Shona", "sot": "Sesotho", "swa": "Swahili", "twi": "Twi",
    "vai": "Vai", "wol": "Wolof", "xho": "Xhosa", "yor": "Yoruba", "zul": "Zulu",
}


def parse_langs(spec: str) -> List[str]:
    if spec.strip().lower() == "all":
        return list(ALL_LANGS)
    langs = [s.strip() for s in spec.split(",") if s.strip()]
    unknown = [l for l in langs if l not in ALL_LANGS]
    if unknown:
        raise ValueError(f"Unknown language codes {unknown}. Valid: {ALL_LANGS}")
    return langs


def _gold(row: dict) -> Optional[float]:
    for key in ("answer_number", "answer"):
        val = row.get(key)
        if val is None:
            continue
        try:
            return float(str(val).replace(",", "").strip())
        except ValueError:
            continue
    return None


def load_lang(lang: str, split: str = "test", dataset_path: Optional[str] = None) -> List[Dict]:
    """Return a list of {lang, id, question, gold}.

    `dataset_path`: optional folder with `{lang}.jsonl` files (offline use / tests).
    """
    if dataset_path:
        path = os.path.join(dataset_path, f"{lang}.jsonl")
        with open(path, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
    else:
        from datasets import load_dataset

        rows = list(load_dataset(DATASET, lang, split=split))
    return [
        {"lang": lang, "id": i, "question": r["question"], "gold": _gold(r)}
        for i, r in enumerate(rows)
    ]


def load_items(langs: List[str], split: str = "test", limit: Optional[int] = None,
               dataset_path: Optional[str] = None) -> List[Dict]:
    items: List[Dict] = []
    by_lang: Dict[str, List[Dict]] = {}
    for lang in langs:
        rows = load_lang(lang, split, dataset_path)
        if limit:
            rows = rows[:limit]
        by_lang[lang] = rows
        items.extend(rows)

    # Alignment check: same index should carry the same gold answer across languages.
    ref = by_lang[langs[0]]
    for lang in langs[1:]:
        mism = sum(
            1 for a, b in zip(ref, by_lang[lang])
            if a["gold"] is not None and b["gold"] is not None and abs(a["gold"] - b["gold"]) > 1e-6
        )
        if mism:
            print(f"[warn] {lang}: {mism} items whose gold answer differs from {langs[0]} at the "
                  f"same index - paired cross-language comparisons may be affected.")
    return items
