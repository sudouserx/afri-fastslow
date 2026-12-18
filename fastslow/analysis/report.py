"""Run the full analysis and write ``RESULTS.md``, ``results.json``, tables and figures."""
from __future__ import annotations

import json
import os
from typing import Any, Dict

import numpy as np
import pandas as pd

from ..config import ExperimentConfig
from . import exploratory as X
from . import figures as F
from . import hypotheses as H
from . import load
from . import router as R
from . import tables as T

DEFAULTS = {"alpha": 0.05, "n_boot": 10000, "sesoi": 0.05, "lid_threshold": 0.5,
            "budgets": ["B50", "full"], "primary_budget": "B50", "pair_budget": "B50"}


def _settings(cfg: ExperimentConfig) -> Dict[str, Any]:
    a = {**DEFAULTS, **cfg.raw.get("analysis", {})}
    a.setdefault("seed", cfg.seed)
    for key in ("h1_langs", "h2_langs", "h3_langs", "h4_langs", "report_langs"):
        if key in a:
            a[key] = cfg.expand_langs(a[key])
    return a


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, pd.DataFrame):
        return o.replace({np.nan: None}).to_dict(orient="records")
    if isinstance(o, (np.floating, float)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _pp(x) -> str:
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:+.1f}"


def _ci(r: Dict) -> str:
    return f"{_pp(r['estimate'])} pts [{_pp(r['ci_low'])}, {_pp(r['ci_high'])}], p = {r['p']:.3g}"


def run(cfg: ExperimentConfig, results_dir: str, out: str) -> Dict[str, Any]:
    a = _settings(cfg)
    fig_dir, tab_dir = os.path.join(out, "figures"), os.path.join(out, "tables")
    os.makedirs(out, exist_ok=True)

    gen = load.generations(results_dir)
    comp = load.comprehension(results_dir, cfg.dataset)
    lid = load.identification(results_dir)
    nllb = load.nllb(results_dir, cfg.dataset)
    flags = load.flags(results_dir)
    if gen.empty:
        raise SystemExit(f"No generations found under {results_dir}")

    main = a["main_model"]
    res: Dict[str, Any] = {"settings": a, "n_generations": int(len(gen))}

    # Confirmatory -----------------------------------------------------------------
    res["H1"] = H.h1(gen, comp, a)
    res["H2"] = H.h2(gen, a)
    res["H3"] = H.h3(gen, lid, a) if not lid.empty else {"status": "no identification data"}
    res["H4"] = H.h4(gen, comp, a) if "pair" in a else {"status": "no model pair configured"}
    if flags is not None and flags["flagged"].any():
        excl = set(map(tuple, flags.loc[flags["flagged"], ["lang", "id"]].itertuples(index=False)))
        res["H2_without_flagged_items"] = H.h2(gen, a, exclude=excl)
        res["data_flags"] = flags.groupby("lang")["flagged"].agg(["sum", "size"]).reset_index()

    # Exploratory ------------------------------------------------------------------
    langs = a.get("report_langs") or sorted(gen["lang"].unique())
    acc = X.accuracy_table(gen)
    T.write(acc, tab_dir, "accuracy_all_arms", "Accuracy and generation statistics for every arm.")
    res["main_table"] = T.main_results(gen, comp, lid, main, langs)
    T.write(res["main_table"], tab_dir, "main_results",
            f"{main}: identification, comprehension and accuracy (%).",
            pct_cols=[c for c in res["main_table"].columns if c != "Language"])
    ll = X.language_level(gen, comp, main, a["primary_budget"])
    res["language_level"] = {k: v for k, v in ll.items() if k != "table"}
    T.write(ll["table"], tab_dir, "language_level", "Per-language comprehension and thinking gain.")
    inputs = X.input_conditions(gen, main, a.get("h2_langs", langs), ["off", a["primary_budget"]])
    T.write(inputs, tab_dir, "inputs", "Accuracy by input form.")
    fl = X.floors(gen, main)
    T.write(fl, tab_dir, "floors", "Accuracy with numbers only and with shuffled words.")
    orth = X.orthography(gen, main)
    T.write(orth, tab_dir, "orthography", "Accuracy with simplified orthography.")
    fmt = X.prompt_formats(gen, main)
    T.write(fmt, tab_dir, "prompt_formats", "Greedy accuracy across prompt formats.")
    idsum = X.identification_summary(lid)
    T.write(idsum, tab_dir, "identification", "Language identification accuracy.")
    curves = X.budget_curves(gen)
    T.write(curves, tab_dir, "budget_curves", "Accuracy and tokens by thinking level.")
    if "sizes" in a:
        sc = X.scale(gen, comp, lid, a["sizes"], a.get("h1_langs", langs))
        T.write(sc, tab_dir, "scale", "Model size sweep.")
    else:
        sc = pd.DataFrame()
    if not nllb.empty:
        T.write(nllb.groupby("lang")[[c for c in nllb.columns if c not in ("lang", "id")]].mean().reset_index(),
                tab_dir, "nllb_quality", "NLLB translation quality against the English MGSM question.")

    rt = R.build_table(gen, lid, nllb, main, a.get("h1_langs", langs))
    router_res: Dict[str, Any] = {}
    if not rt.empty and rt["lang"].nunique() >= 2:
        try:
            router_res = R.evaluate(rt, np.array(a.get("router_lambdas", [0, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5])))
        except Exception as exc:  # pragma: no cover - reported, analysis continues
            router_res = {"status": f"failed: {type(exc).__name__}: {exc}"}
    res["router"] = router_res

    # Figures ----------------------------------------------------------------------
    figs = [
        F.comprehension_vs_gain(ll["table"], ll.get("spearman_chrf_gain"), fig_dir, main),
        F.inputs(inputs, a.get("h2_langs", langs), "off", fig_dir, main),
        F.inputs(inputs, a.get("h2_langs", langs), a["primary_budget"], fig_dir, main),
        F.tags(gen, main, a.get("h3_langs", langs), "off", fig_dir),
        F.tags(gen, main, a.get("h3_langs", langs), a["primary_budget"], fig_dir),
        F.confusion_heatmap(X.confusion(lid, main), fig_dir, main) if not lid.empty else None,
        F.budget_curves(curves, main, a.get("h1_langs", langs), fig_dir),
        F.scale_lines(sc, a.get("h1_langs", langs), fig_dir),
        F.router_curves(router_res, fig_dir) if "policies" in router_res else None,
    ]
    if "pair" in a:
        figs.append(F.pair(gen, comp, list(a["pair"]), a.get("h4_langs", langs), a["pair_budget"], fig_dir))
    res["figures"] = [f for f in figs if f]

    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(_jsonable(res), f, indent=2)
    with open(os.path.join(out, "RESULTS.md"), "w") as f:
        f.write(markdown(res, a))
    return res


def markdown(res: Dict[str, Any], a: Dict[str, Any]) -> str:
    L = ["# Results\n", f"Main model: `{a['main_model']}`. Generations analysed: {res['n_generations']}.\n",
         "Effects are in percentage points with 95% bootstrap intervals (items, then samples).\n"]

    h1 = res["H1"]
    L.append("## H1: comprehension moderates the thinking gain\n")
    if h1.get("status") == "ok":
        for k, v in h1.items():
            if k.startswith("interaction_"):
                L.append(f"- Interaction {k.split('_', 1)[1]} x comprehension (log-odds per SD of chrF++): "
                         f"{v['coef']:+.3f} [{v['ci_low']:+.3f}, {v['ci_high']:+.3f}], one-sided p = {v['p_one_sided']:.3g}")
        L.append(f"- Supported at primary level {h1['primary_level']}: **{h1['supported']}** "
                 f"({h1['n_items']} items, {h1['n_rows']} answers)\n")
    else:
        L.append(f"- {h1.get('status')}\n")

    h2 = res["H2"]
    L.append("## H2: translated input raises the thinking gain\n")
    for level, r in h2.get("levels", {}).items():
        if r.get("status") == "ok":
            L.append(f"- {level}, pooled difference-in-differences: {_ci(r['pooled'])} ({r['n_items']} items)")
            for lang, v in r["per_language"].items():
                L.append(f"  - {lang}: gain native {_pp(v['gain_native'])}, gain NLLB {_pp(v['gain_nllb'])}, "
                         f"difference {_ci(v)}")
    if "supported" in h2:
        L.append(f"- Supported at {h2['primary_level']}: **{h2['supported']}**")
    if "H2_without_flagged_items" in res and "supported" in res["H2_without_flagged_items"]:
        L.append(f"- Without flagged items: supported = {res['H2_without_flagged_items']['supported']}")
    L.append("")

    h3 = res["H3"]
    L.append("## H3: naming the language versus a placebo sentence\n")
    for level, langs in h3.get("levels", {}).items():
        for lang, r in langs.items():
            extra = f", Holm p = {r['p_holm']:.3g}" if "p_holm" in r else \
                f", 90% interval [{_pp(r.get('tost_low'))}, {_pp(r.get('tost_high'))}] vs +/-{100 * a['sesoi']:.0f}"
            L.append(f"- {level} {lang} (identified {_pp(r['identification_accuracy'])[1:]}%, prediction "
                     f"{r['prediction']}): {_ci(r)}{extra}; supported = {r['supported']}")
    L.append("")

    h4 = res["H4"]
    L.append("## H4: African-language training\n")
    if h4.get("models"):
        L.append(f"- Models: {h4['models']['base']} vs {h4['models']['adapted']}")
    for k in ("comprehension_chrf_difference", "gain_advantage_native", "advantage_native_minus_nllb"):
        if k in h4:
            v = h4[k]
            est = f"{v['estimate']:+.2f} chrF [{v['ci_low']:+.2f}, {v['ci_high']:+.2f}], p = {v['p']:.3g}" \
                if k.startswith("comprehension") else _ci(v)
            L.append(f"- {k.replace('_', ' ')}: {est}")
    L.append(f"- Status: {h4.get('status')}; supported = {h4.get('supported')}\n")

    ll = res.get("language_level", {}).get("spearman_chrf_gain")
    if ll:
        L.append("## Exploratory\n")
        L.append(f"- Spearman correlation of language-level comprehension and thinking gain: "
                 f"rho = {ll['rho']:.2f} (p = {ll['p']:.3g}, {ll['n_languages']} languages)")
    rp = res.get("router", {}).get("policies")
    if rp:
        L.append("- Fixed policies (held-out language and items): " +
                 "; ".join(f"{k} {100 * v['accuracy']:.1f}% at {v['cost']:.0f} tokens" for k, v in rp.items()))
    L.append("\nTables: `tables/`. Figures: `figures/`. Full numbers: `results.json`.\n")
    return "\n".join(L)
