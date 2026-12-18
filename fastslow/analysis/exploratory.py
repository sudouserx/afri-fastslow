"""Descriptive and exploratory analyses."""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd


def accuracy_table(gen: pd.DataFrame) -> pd.DataFrame:
    """Accuracy and generation statistics for every model x arm x language."""
    keys = ["model", "condition", "format", "level", "decoding", "lang"]
    g = gen.groupby(keys)
    out = g.agg(accuracy=("correct", "mean"), n_items=("id", "nunique"), n_answers=("correct", "size"),
                thinking_tokens=("thinking_tokens", "mean"), answer_tokens=("answer_tokens", "mean"),
                forced_stop_rate=("forced_stop", "mean"), answer_truncated_rate=("answer_truncated", "mean"))
    out["parse_failure_rate"] = g["parse_method"].apply(lambda s: float((s == "none").mean()))
    return out.reset_index()


def _acc(gen, **f) -> pd.Series:
    sel = gen
    for k, v in f.items():
        sel = sel[sel[k].isin(v)] if isinstance(v, (list, tuple)) else sel[sel[k] == v]
    return sel.groupby("lang")["correct"].mean()


def input_conditions(gen: pd.DataFrame, model: str, langs: List[str], levels: List[str]) -> pd.DataFrame:
    """Accuracy by input form (native, self-translated, NLLB) and thinking level, with the
    English-question accuracy of the same model as reference."""
    rows = []
    for level in levels:
        dec = "sampled" if level == "off" else None
        for cond in ("native", "selftrans", "nllb"):
            f = dict(model=model, condition=cond, format="p0", level=level)
            if dec:
                f["decoding"] = dec
            acc = _acc(gen, **f)
            for lang in langs:
                if lang in acc:
                    rows.append({"level": level, "input": cond, "lang": lang, "accuracy": acc[lang]})
        f = dict(model=model, condition="native", format="p0", level=level, lang="eng")
        if dec:
            f["decoding"] = dec
        eng = _acc(gen, **f)
        if "eng" in eng:
            rows.append({"level": level, "input": "english_reference", "lang": "eng", "accuracy": eng["eng"]})
    return pd.DataFrame(rows)


def floors(gen: pd.DataFrame, model: str) -> pd.DataFrame:
    rows = []
    for level in ("off", "B50"):
        for cond in ("native", "numbers", "shuffled"):
            f = dict(model=model, condition=cond, format="p0", level=level)
            if level == "off":
                f["decoding"] = "sampled"
            for lang, acc in _acc(gen, **f).items():
                rows.append({"level": level, "condition": cond, "lang": lang, "accuracy": acc})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    wide = df.pivot_table(index=["level", "lang"], columns="condition", values="accuracy").reset_index()
    if {"native", "numbers"} <= set(wide.columns):
        wide["above_numbers_floor"] = wide["native"] - wide["numbers"]
    return wide


def orthography(gen: pd.DataFrame, model: str) -> pd.DataFrame:
    rows = []
    for level in ("off", "B50", "full"):
        for cond in ("native", "orthography"):
            f = dict(model=model, condition=cond, format="p0", level=level, lang=["yor", "hau"])
            if level == "off":
                f["decoding"] = "sampled"
            for lang, acc in _acc(gen, **f).items():
                rows.append({"level": level, "condition": cond, "lang": lang, "accuracy": acc})
    return pd.DataFrame(rows)


def prompt_formats(gen: pd.DataFrame, model: str) -> pd.DataFrame:
    sel = gen[(gen["model"] == model) & (gen["condition"] == "native") & (gen["level"] == "off")
              & (gen["decoding"] == "greedy")]
    if sel.empty:
        return pd.DataFrame()
    t = sel.groupby(["lang", "format"])["correct"].mean().unstack("format")
    t["spread"] = t.max(axis=1) - t.min(axis=1)
    return t.reset_index()


def language_level(gen: pd.DataFrame, comp: pd.DataFrame, model: str, level: str = "B50") -> Dict[str, Any]:
    """Per language: mean comprehension score and thinking gain (level minus off)."""
    off = _acc(gen, model=model, condition="native", format="p0", level="off", decoding="sampled")
    th = _acc(gen, model=model, condition="native", format="p0", level=level)
    c = comp[comp["model"] == model].groupby("lang")[["chrf", "number_transfer"]].mean()
    df = pd.DataFrame({"off": off, level: th}).join(c, how="inner").dropna(subset=["off", level])
    df["gain"] = df[level] - df["off"]
    df = df.reset_index().rename(columns={"index": "lang"})
    res: Dict[str, Any] = {"table": df}
    if len(df) >= 4:
        from scipy.stats import spearmanr

        rho, p = spearmanr(df["chrf"], df["gain"])
        res["spearman_chrf_gain"] = {"rho": float(rho), "p": float(p), "n_languages": int(len(df))}
    return res


def identification_summary(lid: pd.DataFrame) -> pd.DataFrame:
    if lid.empty:
        return lid
    return (lid.groupby(["model_id", "source", "lang"])
            .agg(choice_accuracy=("correct_choice", "mean"), free_accuracy=("correct_free", "mean"),
                 p_true=("p_true", "mean"), n=("id", "size"))
            .reset_index())


def confusion(lid: pd.DataFrame, model: str, source: str = "afrimgsm") -> pd.DataFrame:
    sel = lid[(lid["model_id"] == model) & (lid["source"] == source)]
    if sel.empty:
        return pd.DataFrame()
    return pd.crosstab(sel["lang"], sel["pred_choice"].fillna("none"), normalize="index")


def scale(gen: pd.DataFrame, comp: pd.DataFrame, lid: pd.DataFrame, sizes: Dict[str, float],
          langs: List[str]) -> pd.DataFrame:
    rows = []
    for model, params in sizes.items():
        off = _acc(gen, model=model, condition="native", format="p0", level="off", decoding="sampled")
        b50 = _acc(gen, model=model, condition="native", format="p0", level="B50")
        c = comp[comp["model"] == model].groupby("lang")["chrf"].mean()
        i = lid[(lid["model_id"] == model) & (lid["source"] == "afrimgsm")].groupby("lang")["correct_choice"].mean() \
            if not lid.empty else pd.Series(dtype=float)
        for lang in langs:
            rows.append({"model": model, "params_b": params, "lang": lang, "off": off.get(lang, np.nan),
                         "B50": b50.get(lang, np.nan), "chrf": c.get(lang, np.nan), "identification": i.get(lang, np.nan)})
    return pd.DataFrame(rows)


def budget_curves(gen: pd.DataFrame) -> pd.DataFrame:
    sel = gen[(gen["condition"] == "native") & (gen["format"] == "p0")
              & ((gen["level"] != "off") | (gen["decoding"] == "sampled"))]
    t = sel.assign(tokens=sel["thinking_tokens"] + sel["answer_tokens"])
    return (t.groupby(["model", "lang", "level"])
            .agg(accuracy=("correct", "mean"), tokens=("tokens", "mean"), forced_stop_rate=("forced_stop", "mean"))
            .reset_index())
