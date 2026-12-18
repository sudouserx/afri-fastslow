"""Load session outputs into tidy pandas frames."""
from __future__ import annotations

import glob
import os
from typing import Dict, Optional

import numpy as np
import pandas as pd

from .. import data
from ..io import ResultPaths, read_jsonl
from ..metrics import chrf, number_transfer


def _rows(results_dir: str, kind: str):
    for f in sorted(glob.glob(os.path.join(results_dir, "*", "*.jsonl"))):
        owner = os.path.basename(os.path.dirname(f))
        if owner.startswith("_") or owner in ("derived", "checks", "metrics"):
            continue
        for r in read_jsonl(f):
            if r.get("type") == kind:
                yield {"owner": owner, "task": os.path.splitext(os.path.basename(f))[0], **r}


def generations(results_dir: str) -> pd.DataFrame:
    df = pd.DataFrame([{k: v for k, v in r.items() if k != "text"} for r in _rows(results_dir, "generation")])
    if df.empty:
        return df
    df["budget"] = df["budget"].fillna("off")
    df["level"] = np.where(df["mode"] == "off", "off", df["budget"])
    df["correct"] = df["correct"].astype(float)
    return df


def comprehension(results_dir: str, dataset: Dict) -> pd.DataFrame:
    english = data.english_reference(dataset)
    rows = []
    for r in _rows(results_dir, "comprehension"):
        ref = english.get(int(r["id"]))
        if ref is None:
            continue
        rows.append({"model": r["owner"], "lang": r["lang"], "id": int(r["id"]),
                     "chrf": chrf(r["text_en"], ref["question"]),
                     "number_transfer": number_transfer(r["text_en"], ref["question"])})
    df = pd.DataFrame(rows)
    comet_path = ResultPaths(results_dir).metrics("comet")
    if not df.empty and os.path.exists(comet_path):
        comet = pd.DataFrame(read_jsonl(comet_path))
        comet = comet[comet["owner"] != "nllb"].rename(columns={"owner": "model"})
        df = df.merge(comet[["model", "lang", "id", "comet", "comet_reliable"]], on=["model", "lang", "id"], how="left")
    return df


def nllb(results_dir: str, dataset: Dict) -> pd.DataFrame:
    english = data.english_reference(dataset)
    fwd = [r for r in _rows(results_dir, "nllb") if r.get("direction") == "forward"]
    back = {(r["lang"], int(r["id"])): r["text_back"] for r in _rows(results_dir, "nllb")
            if r.get("direction") == "roundtrip"}
    rows = []
    sources: Dict[str, Dict[int, Dict]] = {}
    for r in fwd:
        lang, iid = r["lang"], int(r["id"])
        if lang not in sources:
            sources[lang] = {it["id"]: it for it in data.load_items(dataset, lang)}
        src = sources[lang][iid]["question"]
        row = {"lang": lang, "id": iid, "nllb_tokens": r["n_tokens"],
               "nllb_chrf": chrf(r["text_en"], english[iid]["question"]),
               "nllb_number_transfer": number_transfer(r["text_en"], english[iid]["question"])}
        if (lang, iid) in back:
            row["roundtrip_chrf"] = chrf(back[(lang, iid)], src)
        rows.append(row)
    return pd.DataFrame(rows)


def identification(results_dir: str) -> pd.DataFrame:
    df = pd.DataFrame(list(_rows(results_dir, "lid")))
    if not df.empty:
        df["correct_choice"] = (df["pred_choice"] == df["lang"]).astype(float)
        df["correct_free"] = (df["pred_free"] == df["lang"]).astype(float)
        df = df.rename(columns={"owner": "model_id"})
    return df


def flags(results_dir: str) -> Optional[pd.DataFrame]:
    path = ResultPaths(results_dir).checks()
    if not os.path.exists(path):
        return None
    df = pd.DataFrame(read_jsonl(path))
    df["flagged"] = ~(df["lid_ok"] & df["digits_match"] & ~df["length_outlier"] & df["gold_matches_english"])
    return df


def item_accuracy(gen: pd.DataFrame, **filters) -> pd.Series:
    """Mean correctness per (lang, id) under equality filters on columns."""
    sel = gen
    for col, val in filters.items():
        sel = sel[sel[col].isin(val)] if isinstance(val, (list, tuple, set)) else sel[sel[col] == val]
    return sel.groupby(["lang", "id"])["correct"].mean()


def item_samples(gen: pd.DataFrame, **filters) -> pd.Series:
    """Array of per-sample correctness per (lang, id)."""
    sel = gen
    for col, val in filters.items():
        sel = sel[sel[col].isin(val)] if isinstance(val, (list, tuple, set)) else sel[sel[col] == val]
    return sel.sort_values("sample").groupby(["lang", "id"])["correct"].apply(lambda s: s.to_numpy(float))
