"""Write tables as CSV and as LaTeX (booktabs) fragments."""
from __future__ import annotations

import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .. import languages as L

_LATEX_ESCAPE = {"&": r"\&", "%": r"\%", "_": r"\_", "#": r"\#", "$": r"\$"}


def _esc(v) -> str:
    s = str(v)
    for k, r in _LATEX_ESCAPE.items():
        s = s.replace(k, r)
    return s


def _fmt(v, pct: bool) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "--"
    if isinstance(v, (float, np.floating)):
        return f"{100 * v:.1f}" if pct else f"{v:.2f}"
    return _esc(v)


def to_latex(df: pd.DataFrame, caption: str, label: str, pct_cols: Optional[List[str]] = None) -> str:
    pct_cols = set(pct_cols or [])
    cols = list(df.columns)
    align = "".join("l" if df[c].dtype == object else "r" for c in cols)
    lines = [r"\begin{table}[t]", r"\centering", r"\small", rf"\begin{{tabular}}{{{align}}}", r"\toprule",
             " & ".join(_esc(c) for c in cols) + r" \\", r"\midrule"]
    for _, row in df.iterrows():
        lines.append(" & ".join(_fmt(row[c], c in pct_cols) for c in cols) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", rf"\caption{{{_esc(caption)}}}", rf"\label{{{label}}}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def write(df: pd.DataFrame, out: str, name: str, caption: str, pct_cols: Optional[List[str]] = None) -> Optional[str]:
    if df is None or df.empty:
        return None
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, f"{name}.csv"), index=False)
    with open(os.path.join(out, f"{name}.tex"), "w") as f:
        f.write(to_latex(df, caption, f"tab:{name}", pct_cols))
    return name


def main_results(gen: pd.DataFrame, comp: pd.DataFrame, lid: pd.DataFrame, model: str, langs: List[str]) -> pd.DataFrame:
    """One row per language: identification, comprehension and accuracy for each arm."""
    g = gen[(gen["model"] == model) & (gen["format"] == "p0")]

    def acc(cond, level):
        s = g[(g["condition"] == cond) & (g["level"] == level)]
        if level == "off":
            s = s[s["decoding"] == "sampled"]
        return s.groupby("lang")["correct"].mean()

    cols: Dict[str, pd.Series] = {}
    if not lid.empty:
        cols["Identified"] = lid[(lid["model_id"] == model) & (lid["source"] == "afrimgsm")].groupby("lang")["correct_choice"].mean()
    if not comp.empty:
        cols["chrF++"] = comp[comp["model"] == model].groupby("lang")["chrf"].mean() / 100.0
    for cond, cl in (("native", "Native"), ("nllb", "NLLB")):
        for level in ("off", "B50", "full"):
            cols[f"{cl} {level}"] = acc(cond, level)
    df = pd.DataFrame(cols)
    df = df.reindex([l for l in langs if l in df.index]).reset_index().rename(columns={"index": "lang"})
    df.insert(0, "Language", [L.LANGUAGES[c].name if c in L.LANGUAGES else c for c in df.pop("lang")])
    return df.dropna(axis=1, how="all")
