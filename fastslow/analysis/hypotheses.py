"""Confirmatory tests H1-H4 (see the README for their statements).

Notation: *off* = thinking off (mean of sampled answers), *B50* and *full* = thinking under
a token budget (one answer). Thinking gain = accuracy with thinking minus accuracy off.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from .load import item_accuracy, item_samples
from .stats import bootstrap, cluster_logit, holm, mcnemar_exact, summarize


def _keys(*series: pd.Series, langs: List[str], exclude: Optional[Set[Tuple[str, int]]] = None):
    common = set(series[0].index)
    for s in series[1:]:
        common &= set(s.index)
    keys = sorted(k for k in common if k[0] in langs and not (exclude and k in exclude))
    return keys


def _matrix(s: pd.Series, keys) -> np.ndarray:
    arrs = [s[k] for k in keys]
    k = min(len(a) for a in arrs)
    return np.stack([a[:k] for a in arrs])


def _vector(s: pd.Series, keys) -> np.ndarray:
    return np.array([float(s[k]) for k in keys])


# ----------------------------------------------------------------------------- H1
def h1(gen: pd.DataFrame, comp: pd.DataFrame, a: Dict[str, Any]) -> Dict[str, Any]:
    """Thinking gain increases with item-level comprehension, within language."""
    main, langs = a["main_model"], a["h1_langs"]
    g = gen[(gen["model"] == main) & (gen["condition"] == "native") & (gen["format"] == "p0")
            & gen["lang"].isin(langs)]
    g = g[((g["level"] == "off") & (g["decoding"] == "sampled")) | g["level"].isin(a["budgets"])]
    c = comp[comp["model"] == main][["lang", "id", "chrf"]].copy()
    c["comp_z"] = c.groupby("lang")["chrf"].transform(lambda x: (x - x.mean()) / (x.std(ddof=0) or 1.0))
    d = g.merge(c, on=["lang", "id"])
    if d.empty or d["level"].nunique() < 2:
        return {"status": "insufficient data"}
    d = d.assign(item=d["id"].astype(str))
    try:
        coefs = cluster_logit(d, "correct ~ C(level, Treatment('off')) * comp_z + C(lang)", "item")
    except Exception as exc:  # e.g. perfect separation in tiny samples
        return {"status": f"model failed: {type(exc).__name__}: {exc}"}
    res: Dict[str, Any] = {"status": "ok", "n_rows": int(len(d)), "n_items": int(d[["lang", "id"]].drop_duplicates().shape[0])}
    for level in a["budgets"]:
        key = f"C(level, Treatment('off'))[T.{level}]:comp_z"
        if key in coefs:
            c_ = coefs[key]
            p_one = c_["p_two_sided"] / 2 if c_["coef"] > 0 else 1 - c_["p_two_sided"] / 2
            res[f"interaction_{level}"] = {**c_, "p_one_sided": p_one}
    res["coefficients"] = coefs
    res["primary_level"] = a["primary_budget"]
    primary = res.get(f"interaction_{a['primary_budget']}")
    res["supported"] = bool(primary and primary["coef"] > 0 and primary["p_one_sided"] < a["alpha"])
    return res


# ----------------------------------------------------------------------------- H2
def h2(gen: pd.DataFrame, a: Dict[str, Any], exclude: Optional[Set[Tuple[str, int]]] = None) -> Dict[str, Any]:
    """Translating the input into English raises the thinking gain (difference-in-differences).

    Estimated for every budget level; the confirmatory test uses ``primary_budget``.
    """
    res: Dict[str, Any] = {"status": "ok", "primary_level": a["primary_budget"], "levels": {}}
    for level in a["budgets"]:
        r = _h2_level(gen, a, level, exclude)
        res["levels"][level] = r
    prim = res["levels"].get(a["primary_budget"], {})
    if prim.get("status") != "ok":
        return {"status": "insufficient data", **res}
    res["supported"] = prim["pooled"]["estimate"] > 0 and prim["pooled"]["p"] < a["alpha"]
    return res


def _h2_level(gen, a, level, exclude):
    main, langs = a["main_model"], a["h2_langs"]
    base = dict(model=main, format="p0")
    off_n = item_samples(gen, **base, condition="native", level="off", decoding="sampled")
    th_n = item_accuracy(gen, **base, condition="native", level=level)
    off_t = item_samples(gen, **base, condition="nllb", level="off", decoding="sampled")
    th_t = item_accuracy(gen, **base, condition="nllb", level=level)
    if min(len(off_n), len(th_n), len(off_t), len(th_t)) == 0:
        return {"status": "insufficient data"}
    keys = _keys(off_n, th_n, off_t, th_t, langs=langs, exclude=exclude)
    if not keys:
        return {"status": "insufficient data"}
    fixed = {"th_n": _vector(th_n, keys), "th_t": _vector(th_t, keys)}
    sampled = {"off_n": _matrix(off_n, keys), "off_t": _matrix(off_t, keys)}
    strata = [k[0] for k in keys]

    def did(F, S):
        return ((F["th_t"] - S["off_t"]) - (F["th_n"] - S["off_n"])).mean(axis=1)

    point, draws = bootstrap(fixed, sampled, did, strata=strata, n_boot=a["n_boot"], seed=a["seed"])
    res = {"status": "ok", "n_items": len(keys), "pooled": summarize(point, draws, a["alpha"], "greater")}
    per_lang = {}
    for lang in langs:
        sel = [i for i, k in enumerate(keys) if k[0] == lang]
        if not sel:
            continue
        p, d = bootstrap({k: v[sel] for k, v in fixed.items()}, {k: v[sel] for k, v in sampled.items()}, did,
                         n_boot=max(1000, a["n_boot"] // 5), seed=a["seed"])
        per_lang[lang] = {**summarize(p, d, a["alpha"], "greater"), "n": len(sel),
                          "gain_native": float((fixed["th_n"][sel] - sampled["off_n"][sel].mean(1)).mean()),
                          "gain_nllb": float((fixed["th_t"][sel] - sampled["off_t"][sel].mean(1)).mean())}
    res["per_language"] = per_lang
    return res


# ----------------------------------------------------------------------------- H3
def h3(gen: pd.DataFrame, lid: pd.DataFrame, a: Dict[str, Any]) -> Dict[str, Any]:
    """Naming the language beats a placebo only where the model misidentifies the language."""
    main, langs, margin = a["main_model"], a["h3_langs"], a["sesoi"]
    ident = lid[(lid["model_id"] == main) & (lid["source"] == "afrimgsm")].groupby("lang")["correct_choice"].mean()
    base = dict(model=main, format="p0")
    out: Dict[str, Any] = {"status": "ok", "identification_threshold": a["lid_threshold"], "levels": {}}
    for level in ["off"] + a["budgets"]:
        per_lang, directional_p = {}, {}
        for lang in langs:
            if level == "off":
                c = item_samples(gen, **base, condition="tag_correct", level="off", decoding="sampled")
                p = item_samples(gen, **base, condition="tag_placebo", level="off", decoding="sampled")
            else:
                c = item_accuracy(gen, **base, condition="tag_correct", level=level)
                p = item_accuracy(gen, **base, condition="tag_placebo", level=level)
            if c.empty or p.empty:
                continue
            keys = _keys(c, p, langs=[lang])
            if not keys:
                continue
            if level == "off":
                fixed, sampled = {}, {"c": _matrix(c, keys), "p": _matrix(p, keys)}
                stat = lambda F, S: (S["c"] - S["p"]).mean(axis=1)
            else:
                fixed, sampled = {"c": _vector(c, keys), "p": _vector(p, keys)}, {}
                stat = lambda F, S: (F["c"] - F["p"]).mean(axis=1)
            acc = float(ident.get(lang, np.nan))
            misidentified = bool(acc < a["lid_threshold"]) if not np.isnan(acc) else None
            pt, draws = bootstrap(fixed, sampled, stat, n_boot=a["n_boot"], seed=a["seed"])
            r = summarize(pt, draws, a["alpha"], "greater" if misidentified else "two-sided",
                          margin=None if misidentified else margin)
            r.update({"n": len(keys), "identification_accuracy": acc, "prediction": "positive" if misidentified else "equivalent"})
            if level != "off":
                cv, pv = fixed["c"], fixed["p"]
                r["mcnemar_p"] = mcnemar_exact(int(((cv == 1) & (pv == 0)).sum()), int(((cv == 0) & (pv == 1)).sum()))
            if misidentified:
                directional_p[lang] = r["p"]
            per_lang[lang] = r
        adj = holm(directional_p) if directional_p else {}
        for lang, r in per_lang.items():
            if r["prediction"] == "positive":
                r["p_holm"] = adj[lang]
                r["supported"] = r["estimate"] > 0 and adj[lang] < a["alpha"]
            else:
                r["supported"] = bool(r.get("equivalent"))
        out["levels"][level] = per_lang
    return out


# ----------------------------------------------------------------------------- H4
def h4(gen: pd.DataFrame, comp: pd.DataFrame, a: Dict[str, Any]) -> Dict[str, Any]:
    """African-language training raises comprehension and the thinking gain on native input,
    and the advantage is smaller on translated input."""
    m_base, m_adapted = a["pair"]
    langs, level = a["h4_langs"], a["pair_budget"]
    res: Dict[str, Any] = {"status": "ok", "models": {"base": m_base, "adapted": m_adapted}, "level": level}

    ca = comp[comp["model"] == m_base].set_index(["lang", "id"])["chrf"]
    cb = comp[comp["model"] == m_adapted].set_index(["lang", "id"])["chrf"]
    if not ca.empty and not cb.empty:
        keys = _keys(ca, cb, langs=langs)
        if keys:
            pt, d = bootstrap({"a": _vector(ca, keys), "b": _vector(cb, keys)}, {},
                              lambda F, S: (F["b"] - F["a"]).mean(axis=1), strata=[k[0] for k in keys],
                              n_boot=a["n_boot"], seed=a["seed"])
            res["comprehension_chrf_difference"] = {**summarize(pt, d, a["alpha"], "greater"), "n": len(keys)}

    series = {}
    for tag, model in (("a", m_base), ("b", m_adapted)):
        for inp in ("native", "nllb"):
            series[f"off_{tag}_{inp}"] = item_samples(gen, model=model, format="p0", condition=inp, level="off", decoding="sampled")
            series[f"th_{tag}_{inp}"] = item_accuracy(gen, model=model, format="p0", condition=inp, level=level)
    if any(s.empty for s in series.values()):
        res["status"] = "insufficient data for gain contrasts"
        return res
    keys = _keys(*series.values(), langs=langs)
    if not keys:
        res["status"] = "insufficient data for gain contrasts"
        return res
    fixed = {k: _vector(v, keys) for k, v in series.items() if k.startswith("th_")}
    sampled = {k: _matrix(v, keys) for k, v in series.items() if k.startswith("off_")}
    strata = [k[0] for k in keys]

    def gain(F, S, tag, inp):
        return F[f"th_{tag}_{inp}"] - S[f"off_{tag}_{inp}"]

    def adv_native(F, S):
        return (gain(F, S, "b", "native") - gain(F, S, "a", "native")).mean(axis=1)

    def interaction(F, S):
        return ((gain(F, S, "b", "native") - gain(F, S, "a", "native"))
                - (gain(F, S, "b", "nllb") - gain(F, S, "a", "nllb"))).mean(axis=1)

    for name, fn in (("gain_advantage_native", adv_native), ("advantage_native_minus_nllb", interaction)):
        pt, d = bootstrap(fixed, sampled, fn, strata=strata, n_boot=a["n_boot"], seed=a["seed"])
        res[name] = {**summarize(pt, d, a["alpha"], "greater"), "n": len(keys)}
    res["supported"] = all(res.get(k, {}).get("estimate", -1) > 0 and res[k]["p"] < a["alpha"]
                           for k in ("comprehension_chrf_difference", "gain_advantage_native",
                                     "advantage_native_minus_nllb"))
    return res
