#!/usr/bin/env python3
"""Analyse a run produced by run_experiment.py.

Outputs, in <run_dir>/analysis/:
  REPORT.md            headline findings + all tables (start here)
  per_language.csv     RQ1/RQ3: accuracy, gains/harms, token costs, fertility
  router.csv           RQ2: calibration and English-tuned router equity
  per_item.csv         one row per (lang, id), for your own digging
  fig1_accuracy.png    fast vs slow accuracy per language
  fig2_tokens.png      generated tokens per question, fast vs slow
  fig3_routing.png     accuracy vs token cost when escalating to slow (per language)
  fig4_fertility.png   tokenizer cost of the same question relative to English

CPU only. Example:  python analyze.py --run_dir results/qwen3-8b
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from fastslow.data import LANG_NAMES
from fastslow.stats import auroc, ece, mcnemar_exact, paired_bootstrap_ci

# Chart tokens (default validated palette, light surface).
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS, NEUTRAL = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#9c9c9c"


# --------------------------------------------------------------------------- loading


def read_jsonl(path: str) -> pd.DataFrame:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return pd.DataFrame(rows)


def load_mode(run_dir: str, mode: str) -> Optional[pd.DataFrame]:
    path = os.path.join(run_dir, "generations", f"{mode}.jsonl")
    if not os.path.exists(path):
        return None
    df = read_jsonl(path)
    return df.drop(columns=["text"], errors="ignore")


def same(a, b) -> bool:
    if a is None or b is None or (isinstance(a, float) and np.isnan(a)) or (isinstance(b, float) and np.isnan(b)):
        return False
    return abs(a - b) <= 1e-6 * max(1.0, abs(b))


def build_items(run_dir: str) -> pd.DataFrame:
    items = read_jsonl(os.path.join(run_dir, "items.jsonl"))
    fast, fs, slow = (load_mode(run_dir, m) for m in ("fast", "fast_samples", "slow"))
    df = items.copy()

    if fast is not None:
        f = fast[fast["sample"] == 0][["lang", "id", "pred", "correct", "output_tokens", "mean_logprob",
                                       "parse_method"]]
        f = f.rename(columns={"pred": "fast_pred", "correct": "fast_correct", "output_tokens": "fast_tokens",
                              "mean_logprob": "fast_logprob", "parse_method": "fast_parse"})
        df = df.merge(f, on=["lang", "id"], how="left")

    if fs is not None:
        recs = []
        for (lang, iid), g in fs.groupby(["lang", "id"]):
            preds = [p for p in g["pred"].tolist()]
            valid = [p for p in preds if p is not None and not (isinstance(p, float) and np.isnan(p))]
            maj, maj_share = None, 0.0
            if valid:
                vals, counts = np.unique(np.round(np.array(valid, dtype=float), 6), return_counts=True)
                maj = float(vals[counts.argmax()])
                maj_share = counts.max() / len(preds)
            recs.append({"lang": lang, "id": iid, "fs_preds": preds, "fs_majority": maj,
                         "fs_majority_share": maj_share, "fs_tokens": int(g["output_tokens"].sum()),
                         "fs_majority_correct": same(maj, g["gold"].iloc[0])})
        s = pd.DataFrame(recs)
        df = df.merge(s, on=["lang", "id"], how="left")
        if "fast_pred" in df:
            df["agreement"] = [
                (sum(same(p, fp) for p in ps) / len(ps)) if isinstance(ps, list) and len(ps) else np.nan
                for ps, fp in zip(df["fs_preds"], df["fast_pred"])
            ]
        df = df.drop(columns=["fs_preds"])

    if slow is not None:
        s = slow[slow["sample"] == 0][["lang", "id", "pred", "correct", "output_tokens", "thinking_tokens",
                                       "truncated", "parse_method"]]
        s = s.rename(columns={"pred": "slow_pred", "correct": "slow_correct", "output_tokens": "slow_tokens",
                              "thinking_tokens": "slow_thinking_tokens", "truncated": "slow_truncated",
                              "parse_method": "slow_parse"})
        df = df.merge(s, on=["lang", "id"], how="left")

    for c in ("fast_correct", "slow_correct", "fs_majority_correct", "slow_truncated"):
        if c in df:
            df[c] = df[c].fillna(False).astype(bool)
    return df


# --------------------------------------------------------------------------- RQ1 / RQ3


def per_language(df: pd.DataFrame, langs: List[str], ref: str, price_per_token: Dict[str, float]) -> pd.DataFrame:
    rows = []
    has_fast, has_slow = "fast_correct" in df, "slow_correct" in df
    ref_df = df[df["lang"] == ref].set_index("id")
    for lang in langs:
        d = df[df["lang"] == lang].set_index("id")
        r = {"lang": lang, "language": LANG_NAMES.get(lang, lang), "n": len(d)}
        q_ratio = (d["question_tokens"] / ref_df["question_tokens"].reindex(d.index)).dropna()
        r["question_tokens"] = d["question_tokens"].mean()
        r["fertility_vs_ref"] = q_ratio.mean() if len(q_ratio) else np.nan
        if has_fast:
            r["fast_acc"] = d["fast_correct"].mean()
            r["fast_tokens"] = d["fast_tokens"].mean()
        if "fs_majority_correct" in d:
            r["sc_majority_acc"] = d["fs_majority_correct"].mean()
        if has_slow:
            r["slow_acc"] = d["slow_correct"].mean()
            r["slow_tokens"] = d["slow_tokens"].mean()
            r["slow_thinking_median"] = d["slow_thinking_tokens"].median()
            r["slow_truncated_pct"] = 100 * d["slow_truncated"].mean()
            ref_slow = ref_df["slow_tokens"].reindex(d.index)
            r["slow_tokens_vs_ref"] = d["slow_tokens"].mean() / ref_slow.mean() if ref_slow.notna().any() else np.nan
        if has_fast and has_slow:
            fc, sc = d["fast_correct"].astype(float), d["slow_correct"].astype(float)
            m, lo, hi = paired_bootstrap_ci(fc, sc)
            r["delta_pp"], r["delta_lo"], r["delta_hi"] = 100 * m, 100 * lo, 100 * hi
            gains = int(((~d["fast_correct"]) & d["slow_correct"]).sum())
            harms = int((d["fast_correct"] & ~d["slow_correct"]).sum())
            r["gains"], r["harms"] = gains, harms
            r["harm_pct_of_fast_correct"] = 100 * harms / max(1, int(d["fast_correct"].sum()))
            r["mcnemar_p"] = mcnemar_exact(gains, harms)
            extra_correct = sc.sum() - fc.sum()
            extra_tokens = d["slow_tokens"].sum() - d["fast_tokens"].sum()
            r["extra_tokens_per_extra_correct"] = extra_tokens / extra_correct if extra_correct > 0 else np.nan
            # Difference-in-differences vs reference language, paired by item id (items are parallel).
            if lang != ref and len(ref_df):
                common = d.index.intersection(ref_df.index)
                d_l = (d.loc[common, "slow_correct"].astype(float) - d.loc[common, "fast_correct"].astype(float))
                d_r = (ref_df.loc[common, "slow_correct"].astype(float) - ref_df.loc[common, "fast_correct"].astype(float))
                m2, lo2, hi2 = paired_bootstrap_ci(d_r, d_l)
                r["did_vs_ref_pp"], r["did_lo"], r["did_hi"] = 100 * m2, 100 * lo2, 100 * hi2
        for mode in ("fast", "slow"):
            if mode in price_per_token and f"{mode}_tokens" in r:
                r[f"usd_per_1k_q_{mode}"] = 1000 * r[f"{mode}_tokens"] * price_per_token[mode]
        rows.append(r)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- RQ2


def routing_curve(d: pd.DataFrame, conf: np.ndarray, signal_cost: np.ndarray):
    """Escalate the k least-confident items to slow, for k = 0..n.

    Returns (escalation fraction, accuracy, mean tokens per question).
    Token cost = fast answer + router signal cost + slow tokens for escalated items.
    """
    order = np.argsort(conf, kind="mergesort")
    fc = d["fast_correct"].to_numpy(float)[order]
    sc = d["slow_correct"].to_numpy(float)[order]
    ft = d["fast_tokens"].to_numpy(float)[order]
    st = d["slow_tokens"].to_numpy(float)[order]
    n = len(d)
    base = ft.sum() + signal_cost.sum()
    acc = np.empty(n + 1)
    tok = np.empty(n + 1)
    cum_s, cum_f, cum_st = np.concatenate([[0], np.cumsum(sc)]), np.concatenate([[0], np.cumsum(fc)]), \
        np.concatenate([[0], np.cumsum(st)])
    for k in range(n + 1):
        acc[k] = (cum_s[k] + (fc.sum() - cum_f[k])) / n
        tok[k] = (base + cum_st[k]) / n
    return np.arange(n + 1) / n, acc, tok, conf[order]


def router_signals(d: pd.DataFrame) -> Dict[str, tuple]:
    """Each signal: (confidence array, per-item signal token cost)."""
    sig = {}
    if "fast_logprob" in d and d["fast_logprob"].notna().any():
        sig["logprob"] = (d["fast_logprob"].fillna(-1e9).to_numpy(float), np.zeros(len(d)))
    if "agreement" in d and d["agreement"].notna().any():
        lp = d["fast_logprob"].fillna(-1e9).to_numpy(float) if "fast_logprob" in d else np.zeros(len(d))
        # agreement first, logprob only breaks ties
        conf = d["agreement"].fillna(0).to_numpy(float) + 1e-6 * (1 / (1 + np.exp(-lp)))
        sig["agreement"] = (conf, d["fs_tokens"].fillna(0).to_numpy(float))
    return sig


def router_table(df: pd.DataFrame, langs: List[str], ref: str):
    if not {"fast_correct", "slow_correct"} <= set(df.columns):
        return pd.DataFrame(), {}
    rows, curves = [], {}
    ref_d = df[df["lang"] == ref].reset_index(drop=True)
    # Operating point tuned on the reference language: least escalation that gets within
    # 1 pp of the best single mode on the reference language.
    taus = {}
    for name, (conf, cost) in router_signals(ref_d).items():
        frac, acc, tok, sorted_conf = routing_curve(ref_d, conf, cost)
        target = max(acc[0], acc[-1]) - 0.01
        k = int(np.argmax(acc >= target))
        taus[name] = sorted_conf[k - 1] if k > 0 else -np.inf  # escalate if conf <= tau

    for lang in langs:
        d = df[df["lang"] == lang].reset_index(drop=True)
        fast_wrong = ~d["fast_correct"].to_numpy(bool)
        fixable = fast_wrong & d["slow_correct"].to_numpy(bool)
        fast_acc, slow_acc = d["fast_correct"].mean(), d["slow_correct"].mean()
        oracle = (d["fast_correct"] | d["slow_correct"]).mean()
        r = {"lang": lang, "fast_acc": fast_acc, "slow_acc": slow_acc, "oracle_acc": oracle}
        if "agreement" in d and d["agreement"].notna().any():
            r["agreement_ece"] = ece(d["agreement"], d["fast_correct"])
            r["agreement_mean"] = d["agreement"].mean()
        for name, (conf, cost) in router_signals(d).items():
            r[f"{name}_auroc"] = auroc(conf, d["fast_correct"].to_numpy(bool))
            frac, acc, tok, _ = routing_curve(d, conf, cost)
            curves.setdefault(lang, {})[name] = (frac, acc, tok)
            esc = conf <= taus[name]
            routed = np.where(esc, d["slow_correct"], d["fast_correct"]).mean()
            r[f"{name}_esc_rate"] = esc.mean()
            r[f"{name}_routed_acc"] = routed
            r[f"{name}_error_recall"] = esc[fast_wrong].mean() if fast_wrong.any() else np.nan
            r[f"{name}_fix_recall"] = esc[fixable].mean() if fixable.any() else np.nan
            r[f"{name}_gain_recovered"] = (routed - fast_acc) / (slow_acc - fast_acc) if slow_acc > fast_acc else np.nan
        curves.setdefault(lang, {})["_points"] = {
            "always fast": (d["fast_tokens"].mean(), fast_acc),
            "always slow": (d["slow_tokens"].mean(), slow_acc),
            "oracle": (np.where(fixable, d["fast_tokens"] + d["slow_tokens"], d["fast_tokens"]).mean(), oracle),
        }
        rows.append(r)
    return pd.DataFrame(rows), curves


# --------------------------------------------------------------------------- figures


def _style(ax, ylabel=None):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, fontsize=9)


def _grouped_bars(ax, labels, series, colors, names, fmt):
    x = np.arange(len(labels))
    w = 0.36
    for i, (vals, col, name) in enumerate(zip(series, colors, names)):
        pos = x + (i - (len(series) - 1) / 2) * (w + 0.02)
        bars = ax.bar(pos, vals, width=w, color=col, label=name, edgecolor="white", linewidth=1)
        for b, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt(v), ha="center", va="bottom",
                        fontsize=8, color=INK2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, color=INK, fontsize=9)


def make_figures(pl: pd.DataFrame, curves: dict, out: str, title_suffix: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [LANG_NAMES.get(l, l) for l in pl["lang"]]
    made = []

    if {"fast_acc", "slow_acc"} <= set(pl.columns):
        fig, ax = plt.subplots(figsize=(1.3 * len(labels) + 2, 4))
        _grouped_bars(ax, labels, [100 * pl["fast_acc"], 100 * pl["slow_acc"]], [BLUE, ORANGE],
                      ["Fast (thinking off)", "Slow (thinking on)"], lambda v: f"{v:.0f}")
        _style(ax, "Accuracy (%)")
        ax.set_ylim(0, 105)
        ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=2, bbox_to_anchor=(1, 1.12))
        ax.set_title(f"AfriMGSM accuracy, fast vs slow{title_suffix}", loc="left", color=INK, fontsize=11, pad=22)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "fig1_accuracy.png"), dpi=200)
        plt.close(fig)
        made.append("fig1_accuracy.png")

    if {"fast_tokens", "slow_tokens"} <= set(pl.columns):
        fig, ax = plt.subplots(figsize=(1.3 * len(labels) + 2, 4))
        _grouped_bars(ax, labels, [pl["fast_tokens"], pl["slow_tokens"]], [BLUE, ORANGE],
                      ["Fast (thinking off)", "Slow (thinking on)"], lambda v: f"{v:,.0f}")
        _style(ax, "Generated tokens per question (mean)")
        ax.set_ylim(0, 1.15 * np.nanmax(pl["slow_tokens"]))
        ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=2, bbox_to_anchor=(1, 1.12))
        ax.set_title(f"Token cost per question{title_suffix}", loc="left", color=INK, fontsize=11, pad=22)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "fig2_tokens.png"), dpi=200)
        plt.close(fig)
        made.append("fig2_tokens.png")

    if curves:
        langs = list(curves)
        ncol = min(3, len(langs))
        nrow = int(np.ceil(len(langs) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.4 * nrow), squeeze=False)
        names = {"logprob": ("Router: fast-answer log-prob (free)", BLUE),
                 "agreement": ("Router: K-sample agreement (+K fast runs)", AQUA)}
        for ax, lang in zip(axes.flat, langs):
            for key, (label, col) in names.items():
                if key in curves[lang]:
                    _, acc, tok = curves[lang][key]
                    ax.plot(tok, 100 * acc, color=col, linewidth=2, label=label)
            for pname, (t, a) in curves[lang]["_points"].items():
                ax.scatter([t], [100 * a], s=36, color=NEUTRAL, zorder=3, edgecolor="white", linewidth=1.5)
                ax.annotate(pname, (t, 100 * a), textcoords="offset points", xytext=(6, 3),
                            fontsize=7.5, color=INK2)
            _style(ax)
            ax.margins(y=0.12)
            ax.set_title(LANG_NAMES.get(lang, lang), loc="left", fontsize=10, color=INK)
            ax.set_xlabel("Mean tokens per question", color=INK2, fontsize=8.5)
        for ax in axes[:, 0]:
            ax.set_ylabel("Accuracy (%)", color=INK2, fontsize=9)
        for ax in list(axes.flat)[len(langs):]:
            ax.axis("off")
        handles, lbls = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, lbls, loc="upper right", frameon=False, fontsize=9, ncol=2)
        fig.suptitle(f"Escalating the least-confident fast answers to slow{title_suffix}", x=0.01, ha="left",
                     color=INK, fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.savefig(os.path.join(out, "fig3_routing.png"), dpi=200)
        plt.close(fig)
        made.append("fig3_routing.png")

    if "fertility_vs_ref" in pl:
        fig, ax = plt.subplots(figsize=(1.0 * len(labels) + 2, 3.6))
        vals = pl["fertility_vs_ref"].to_numpy(float)
        bars = ax.bar(np.arange(len(labels)), vals, width=0.55, color=BLUE)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}×", ha="center", va="bottom", fontsize=8, color=INK2)
        ax.axhline(1.0, color=AXIS, linewidth=1, linestyle="--")
        ax.set_xticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, fontsize=9, color=INK)
        _style(ax, "Question tokens relative to English")
        ax.set_ylim(0, 1.15 * np.nanmax(vals))
        ax.set_title(f"Tokenizer cost of the same question{title_suffix}", loc="left", color=INK, fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "fig4_fertility.png"), dpi=200)
        plt.close(fig)
        made.append("fig4_fertility.png")
    return made


# --------------------------------------------------------------------------- report


def md_table(df: pd.DataFrame, cols: Dict[str, tuple]) -> str:
    """cols: {column: (header, formatter)}"""
    cols = {c: v for c, v in cols.items() if c in df.columns}
    head = "| " + " | ".join(h for h, _ in cols.values()) + " |"
    sep = "|" + "|".join("---" for _ in cols) + "|"
    lines = [head, sep]
    for _, row in df.iterrows():
        cells = []
        for c, (_, fmt) in cols.items():
            v = row[c]
            cells.append("–" if v is None or (isinstance(v, float) and np.isnan(v)) else fmt(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


pct = lambda v: f"{100 * v:.1f}"
f0 = lambda v: f"{v:,.0f}"
f1 = lambda v: f"{v:.1f}"
f2 = lambda v: f"{v:.2f}"
s = str


def headlines(pl: pd.DataFrame, rt: pd.DataFrame, ref: str) -> List[str]:
    out = []
    name = lambda l: LANG_NAMES.get(l, l)
    if "delta_pp" in pl:
        lo, hi = pl.loc[pl["delta_pp"].idxmin()], pl.loc[pl["delta_pp"].idxmax()]
        out.append(f"Thinking changes accuracy by **{lo['delta_pp']:+.1f} pp ({name(lo['lang'])})** to "
                   f"**{hi['delta_pp']:+.1f} pp ({name(hi['lang'])})**; spread across languages "
                   f"{hi['delta_pp'] - lo['delta_pp']:.1f} pp.")
        if "did_vs_ref_pp" in pl:
            sig = pl[(pl["did_lo"] > 0) | (pl["did_hi"] < 0)]
            if len(sig):
                parts = [f"{name(r['lang'])} ({r['did_vs_ref_pp']:+.1f} pp, 95% CI {r['did_lo']:+.1f} to "
                         f"{r['did_hi']:+.1f})" for _, r in sig.iterrows()]
                out.append(f"The thinking gain differs from {name(ref)}'s, with the CI excluding zero, for: "
                           + "; ".join(parts) + ".")
            else:
                out.append(f"No language's thinking gain differs from {name(ref)}'s with a CI excluding zero "
                           f"(the paired difference-in-differences column). At this sample size RQ1 is not yet "
                           f"supported; consider more languages, a second model, or RQ2/RQ3 as the lead.")
        worst = pl.loc[pl["harm_pct_of_fast_correct"].idxmax()]
        if worst["harms"] > 0:
            out.append(f"Overthinking: in {name(worst['lang'])}, slow mode got wrong **{int(worst['harms'])}** "
                       f"answers fast mode had right ({worst['harm_pct_of_fast_correct']:.1f}% of fast-correct items).")
    if "slow_tokens_vs_ref" in pl:
        oth = pl[pl["lang"] != ref]
        if len(oth):
            mx = oth.loc[oth["slow_tokens_vs_ref"].idxmax()]
            out.append(f"Thinking costs **{mx['slow_tokens_vs_ref']:.2f}×** as many tokens per question in "
                       f"{name(mx['lang'])} as in {name(ref)}; the question itself is "
                       f"{mx['fertility_vs_ref']:.2f}× longer in tokens.")
    if "slow_truncated_pct" in pl and pl["slow_truncated_pct"].max() > 2:
        mx = pl.loc[pl["slow_truncated_pct"].idxmax()]
        out.append(f"Warning: {mx['slow_truncated_pct']:.1f}% of slow generations in {name(mx['lang'])} hit "
                   f"the token limit (counted as wrong). Check for repetition loops, or raise --max_tokens_slow.")
    if len(rt) and "logprob_error_recall" in rt:
        lo, hi = rt.loc[rt["logprob_error_recall"].idxmin()], rt.loc[rt["logprob_error_recall"].idxmax()]
        out.append(f"A log-prob router tuned on {name(ref)} sends **{100 * lo['logprob_error_recall']:.0f}%** "
                   f"of fast-mode errors to slow in {name(lo['lang'])} vs "
                   f"**{100 * hi['logprob_error_recall']:.0f}%** in {name(hi['lang'])} (error recall).")
    if len(rt) and "agreement_ece" in rt:
        lo, hi = rt.loc[rt["agreement_ece"].idxmin()], rt.loc[rt["agreement_ece"].idxmax()]
        out.append(f"Self-consistency agreement as a confidence score: calibration error (ECE) ranges from "
                   f"{lo['agreement_ece']:.3f} ({name(lo['lang'])}) to {hi['agreement_ece']:.3f} ({name(hi['lang'])}).")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--ref_lang", default="eng")
    ap.add_argument("--gpu_price_per_hour", type=float, default=1.0774,
                    help="USD/hour of the GPU used, to convert measured throughput into $ per 1k questions. "
                         "Default: AGH Cloud 1x RTX6000Ada.")
    args = ap.parse_args()

    out = os.path.join(args.run_dir, "analysis")
    os.makedirs(out, exist_ok=True)
    meta_path = os.path.join(args.run_dir, "meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}

    df = build_items(args.run_dir)
    order = [l.strip() for l in meta.get("args", {}).get("langs", "").split(",") if l.strip()]
    langs = [l for l in order if l in set(df["lang"])] or sorted(df["lang"].unique())
    ref = args.ref_lang if args.ref_lang in langs else langs[0]
    langs = [ref] + [l for l in langs if l != ref]

    # $ per generated token per mode, from measured wall-clock throughput.
    # Note: modes ran as large batches, so this is a batch-serving cost, not single-user latency.
    price = {}
    for mode, m in meta.get("modes", {}).items():
        if m.get("gen_tokens") and m.get("seconds"):
            price[mode] = (m["seconds"] / m["gen_tokens"]) * args.gpu_price_per_hour / 3600

    pl = per_language(df, langs, ref, price)
    rt, curves = router_table(df, langs, ref)
    df.to_csv(os.path.join(out, "per_item.csv"), index=False)
    pl.to_csv(os.path.join(out, "per_language.csv"), index=False)
    rt.to_csv(os.path.join(out, "router.csv"), index=False)

    model = meta.get("model", "?")
    figs = make_figures(pl, curves, out, f" — {model.split('/')[-1]}")

    rep = [f"# Fast vs slow thinking across African languages — {model}", ""]
    n_items = int(pl["n"].iloc[0]) if len(pl) else 0
    rep += [f"AfriMGSM {meta.get('args', {}).get('split', 'test')}, {n_items} items per language, "
            f"reference language: {LANG_NAMES.get(ref, ref)}. Env: `{json.dumps(meta.get('env', {}))}`", ""]
    rep += ["## Headlines (auto-generated: check them against the tables)", ""]
    rep += [f"- {h}" for h in headlines(pl, rt, ref)] + [""]
    rep += ["## RQ1: does thinking help equally? (accuracy %, paired by item)", ""]
    rep.append(md_table(pl, {
        "language": ("Language", s), "n": ("n", f0), "fast_acc": ("Fast", pct), "slow_acc": ("Slow", pct),
        "delta_pp": ("Δ pp", lambda v: f"{v:+.1f}"), "delta_lo": ("95% CI lo", f1), "delta_hi": ("hi", f1),
        "did_vs_ref_pp": (f"Δ minus {ref} Δ", lambda v: f"{v:+.1f}"), "did_lo": ("CI lo", f1), "did_hi": ("hi", f1),
        "gains": ("Fixed by slow", f0), "harms": ("Broken by slow", f0), "mcnemar_p": ("McNemar p", lambda v: f"{v:.3g}"),
        "sc_majority_acc": ("Fast maj@K", pct),
    }))
    rep += ["", "## RQ3: what does thinking cost, per language?", ""]
    rep.append(md_table(pl, {
        "language": ("Language", s), "question_tokens": ("Q tokens", f0), "fertility_vs_ref": ("Q tokens vs ref", lambda v: f"{v:.2f}×"),
        "fast_tokens": ("Fast out tok", f0), "slow_tokens": ("Slow out tok", f0),
        "slow_tokens_vs_ref": ("Slow tok vs ref", lambda v: f"{v:.2f}×"), "slow_thinking_median": ("Median think tok", f0),
        "slow_truncated_pct": ("Truncated %", f1), "extra_tokens_per_extra_correct": ("Extra tok per extra correct", f0),
        "usd_per_1k_q_fast": ("$ / 1k q fast", lambda v: f"{v:.3f}"), "usd_per_1k_q_slow": ("$ / 1k q slow", lambda v: f"{v:.3f}"),
    }))
    if len(rt):
        rep += ["", "## RQ2: are routing signals equally reliable across languages?", "",
                f"AUROC = how well the signal separates correct from wrong fast answers (0.5 = chance). "
                f"Operating points are tuned on {LANG_NAMES.get(ref, ref)} (least escalation reaching within 1 pp "
                f"of its best single mode) and then applied unchanged to every language: the 'deploy an "
                f"English-tuned router' scenario. Error recall = share of fast-mode errors sent to slow.", ""]
        rep.append(md_table(rt.assign(language=rt["lang"].map(lambda l: LANG_NAMES.get(l, l))), {
            "language": ("Language", s), "oracle_acc": ("Oracle acc", pct),
            "logprob_auroc": ("Log-prob AUROC", f2), "agreement_auroc": ("Agreement AUROC", f2),
            "agreement_ece": ("Agreement ECE", lambda v: f"{v:.3f}"),
            "logprob_esc_rate": ("LP esc %", pct), "logprob_error_recall": ("LP error recall %", pct),
            "logprob_routed_acc": ("LP routed acc", pct), "logprob_gain_recovered": ("LP gain recovered", f2),
            "agreement_esc_rate": ("Agr esc %", pct), "agreement_error_recall": ("Agr error recall %", pct),
            "agreement_routed_acc": ("Agr routed acc", pct),
        }))
    rep += ["", "## Figures", ""] + [f"![{f}]({f})" for f in figs]
    rep += ["", "## Throughput (batch serving on the rented GPU)", ""]
    for mode, m in meta.get("modes", {}).items():
        if m.get("seconds"):
            rep.append(f"- {mode}: {m['gen_tokens']:,} tokens in {m['seconds'] / 60:.1f} min "
                       f"({m['gen_tokens'] / m['seconds']:,.0f} tok/s), {m['prompts']} prompts")
    rep += ["", "## Notes", "",
            "- Truncated slow generations count as wrong. Check `per_item.csv` (`slow_truncated`) and the raw "
            "text in `generations/slow.jsonl` before you interpret a language's slow accuracy.",
            "- `parse_method == none` means no number was found. Inspect a few per language for "
            "answer-format failures (e.g. Ge'ez numerals) that are not reasoning failures.",
            "- The token-to-$ conversion uses measured batch throughput on one GPU type. It shows relative cost "
            "between languages and modes, not API pricing."]
    with open(os.path.join(out, "REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(rep) + "\n")

    print("\n".join(rep[:12]))
    print(f"\nWrote {out}/REPORT.md, CSVs and {len(figs)} figures.")


if __name__ == "__main__":
    main()
