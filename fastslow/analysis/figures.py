"""Paper figures (PDF and PNG). Every function returns the written base name, or None."""
from __future__ import annotations

import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .. import languages as L

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS, NEUTRAL = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#9c9c9c"


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
                         "pdf.fonttype": 42})
    return plt


def _style(ax, ylabel=None, xlabel=None):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if ylabel:
        ax.set_ylabel(ylabel)
    if xlabel:
        ax.set_xlabel(xlabel)


def _save(fig, out: str, name: str) -> str:
    os.makedirs(out, exist_ok=True)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=200)
    import matplotlib.pyplot as plt

    plt.close(fig)
    return name


def _name(code: str) -> str:
    return L.LANGUAGES[code].name if code in L.LANGUAGES else code


def _end_labels(ax, points, min_gap: float = 0.06):
    """Name each line at its last point, spreading labels apart vertically so none overlap.

    ``points``: list of (label, x, y). ``min_gap`` is a fraction of the y-axis range.
    """
    if not points:
        return
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * min_gap
    pts = sorted(points, key=lambda p: p[2])
    ys = [p[2] for p in pts]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + gap)
    for (label, x, y), ly in zip(pts, ys):
        ax.annotate(label, (x, y), xytext=(x, ly), textcoords="data", fontsize=7, color=INK2, va="center",
                    ha="left", annotation_clip=False)
    ax.margins(x=0.15)


def _grouped(ax, langs, series: Dict[str, Dict[str, float]], fmt=lambda v: f"{v:.0f}", scale: float = 100.0):
    x = np.arange(len(langs))
    k = len(series)
    w = 0.8 / max(k, 1)
    for i, (label, vals) in enumerate(series.items()):
        v = [scale * vals.get(l, np.nan) for l in langs]
        bars = ax.bar(x + (i - (k - 1) / 2) * w, v, width=w * 0.92, color=SERIES[i], label=label)
        for b, val in zip(bars, v):
            if not np.isnan(val):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt(val), ha="center", va="bottom",
                        fontsize=7, color=INK2)
    ax.set_xticks(x)
    ax.set_xticklabels([_name(l) for l in langs], color=INK)


def comprehension_vs_gain(table: pd.DataFrame, rho: Optional[Dict], out: str, model: str) -> Optional[str]:
    if table is None or table.empty:
        return None
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.scatter(table["chrf"], 100 * table["gain"], s=36, color=SERIES[0], edgecolor="white", linewidth=1.2, zorder=3)
    for _, r in table.iterrows():
        ax.annotate(_name(r["lang"]), (r["chrf"], 100 * r["gain"]), textcoords="offset points", xytext=(4, 3),
                    fontsize=7, color=INK2)
    ax.axhline(0, color=AXIS, linewidth=0.8)
    _style(ax, "Thinking gain, B50 minus off (points)", "Comprehension: chrF++ of the model's English translation")
    sub = f"Spearman rho = {rho['rho']:.2f} over {rho['n_languages']} languages" if rho else ""
    ax.set_title(f"Comprehension and thinking gain by language ({model})\n{sub}", loc="left", fontsize=9)
    return _save(fig, out, "fig_comprehension_vs_gain")


def inputs(df: pd.DataFrame, langs: List[str], level: str, out: str, model: str) -> Optional[str]:
    if df.empty:
        return None
    d = df[df["level"] == level]
    series = {}
    for cond, label in (("native", "Native question"), ("selftrans", "Self-translated"), ("nllb", "NLLB English")):
        s = d[d["input"] == cond].set_index("lang")["accuracy"].to_dict()
        if s:
            series[label] = s
    if not series:
        return None
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    _grouped(ax, langs, series)
    ref = d[d["input"] == "english_reference"]["accuracy"]
    if len(ref):
        ax.axhline(100 * float(ref.iloc[0]), color=NEUTRAL, linestyle="--", linewidth=1, label="English question")
    _style(ax, "Accuracy (%)")
    ax.set_ylim(0, 108)
    ax.legend(frameon=False, fontsize=7, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0))
    ax.set_title(f"Accuracy by input form, thinking {level} ({model})", loc="left", fontsize=9, pad=22)
    return _save(fig, out, f"fig_inputs_{level}")


def tags(gen: pd.DataFrame, model: str, langs: List[str], level: str, out: str) -> Optional[str]:
    sel = gen[(gen["model"] == model) & (gen["format"] == "p0") & (gen["level"] == level)]
    if level == "off":
        sel = sel[sel["decoding"] == "sampled"]
    series = {}
    for cond, label in (("tag_correct", "Correct language name"), ("tag_placebo", "Placebo sentence"),
                        ("tag_wrong", "Wrong language name")):
        s = sel[sel["condition"] == cond].groupby("lang")["correct"].mean().to_dict()
        if s:
            series[label] = s
    if not series:
        return None
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    _grouped(ax, langs, series)
    _style(ax, "Accuracy (%)")
    ax.set_ylim(0, 108)
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0))
    ax.set_title(f"Effect of naming the language, thinking {level} ({model})", loc="left", fontsize=9, pad=22)
    return _save(fig, out, f"fig_tags_{level}")


def pair(gen: pd.DataFrame, comp: pd.DataFrame, models: List[str], langs: List[str], level: str, out: str) -> Optional[str]:
    if comp.empty:
        return None
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4))
    c = {m: comp[comp["model"] == m].groupby("lang")["chrf"].mean().to_dict() for m in models}
    _grouped(axes[0], langs, c, scale=1.0)
    _style(axes[0], "chrF++")
    axes[0].set_title("Comprehension", loc="left", fontsize=9)
    gains = {}
    for m in models:
        g = gen[(gen["model"] == m) & (gen["condition"] == "native") & (gen["format"] == "p0")]
        off = g[(g["level"] == "off") & (g["decoding"] == "sampled")].groupby("lang")["correct"].mean()
        th = g[g["level"] == level].groupby("lang")["correct"].mean()
        gains[m] = (th - off).dropna().to_dict()
    _grouped(axes[1], langs, gains, fmt=lambda v: f"{v:+.0f}")
    axes[1].axhline(0, color=AXIS, linewidth=0.8)
    _style(axes[1], f"Thinking gain, {level} minus off (points)")
    axes[1].set_title("Gain from thinking, native input", loc="left", fontsize=9)
    axes[1].legend(frameon=False, fontsize=7)
    return _save(fig, out, "fig_exposure_pair")


def scale_lines(df: pd.DataFrame, langs: List[str], out: str) -> Optional[str]:
    if df.empty or df["params_b"].nunique() < 2:
        return None
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    for ax, col, label in zip(axes, ("identification", "chrf", "off"),
                              ("Identification accuracy (%)", "Comprehension (chrF++)", "Accuracy, thinking off (%)")):
        ends = []
        for i, lang in enumerate(langs):
            d = df[df["lang"] == lang].sort_values("params_b")
            if d[col].notna().sum() == 0:
                continue
            yv = d[col] * (1.0 if col == "chrf" else 100.0)
            ax.plot(d["params_b"], yv, marker="o", markersize=3.5, linewidth=1.6, color=SERIES[i % len(SERIES)])
            last = d.dropna(subset=[col]).iloc[-1]
            ends.append((_name(lang), last["params_b"] * 1.08, last[col] * (1.0 if col == "chrf" else 100.0)))
        ax.set_xscale("log")
        sizes = sorted(df["params_b"].unique())
        ax.set_xticks(sizes)
        ax.set_xticklabels([f"{v:g}" for v in sizes])
        ax.xaxis.set_minor_locator(__import__("matplotlib").ticker.NullLocator())
        _style(ax, label, "Parameters (billions)")
        _end_labels(ax, ends)
    fig.suptitle("Qwen3 model size", x=0.01, ha="left", fontsize=9, color=INK)
    return _save(fig, out, "fig_scale")


def confusion_heatmap(conf: pd.DataFrame, out: str, model: str) -> Optional[str]:
    if conf.empty:
        return None
    plt = _plt()
    cols = [c for c in conf.columns if conf[c].max() >= 0.05]
    conf = conf[cols]
    fig, ax = plt.subplots(figsize=(0.42 * len(cols) + 2.2, 0.32 * len(conf) + 1.4))
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#9dc8f7", "#257de0", "#0e3d7e"])
    ax.imshow(conf.to_numpy(), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([_name(c) if c in L.LANGUAGES else L.LID_OPTIONS.get(c, c) for c in cols],
                       rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(len(conf)))
    ax.set_yticklabels([_name(c) for c in conf.index], fontsize=7)
    for i in range(len(conf)):
        for j in range(len(cols)):
            v = conf.iat[i, j]
            if v >= 0.05:
                ax.text(j, i, f"{100 * v:.0f}", ha="center", va="center", fontsize=6,
                        color="white" if v > 0.55 else INK)
    ax.set_xlabel("Predicted language")
    ax.set_ylabel("Language of the question")
    ax.set_title(f"Language identification (forced choice), {model}", loc="left", fontsize=9)
    return _save(fig, out, "fig_identification")


def budget_curves(df: pd.DataFrame, model: str, langs: List[str], out: str) -> Optional[str]:
    d = df[df["model"] == model]
    if d.empty:
        return None
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    order = {"off": 0, "B50": 1, "full": 2}
    ends = []
    for i, lang in enumerate(langs):
        s = d[d["lang"] == lang].assign(o=lambda x: x["level"].map(order)).sort_values("o")
        if s.empty:
            continue
        ax.plot(s["tokens"], 100 * s["accuracy"], marker="o", markersize=3.5, linewidth=1.6, color=SERIES[i % len(SERIES)])
        last = s.iloc[-1]
        ends.append((_name(lang), last["tokens"] * 1.08, 100 * last["accuracy"]))
    ax.set_xscale("log")
    _style(ax, "Accuracy (%)", "Mean generated tokens per answer (off, B50, full)")
    _end_labels(ax, ends)
    ax.set_title(f"Accuracy against thinking budget ({model})", loc="left", fontsize=9)
    return _save(fig, out, "fig_budget_curves")


def router_curves(res: Dict, out: str) -> Optional[str]:
    if not res or "comprehension_aware" not in res:
        return None
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    for i, (key, label) in enumerate((("comprehension_aware", "Router with translate actions"),
                                      ("fast_slow", "Fast/slow router"))):
        if key in res:
            c = res[key].sort_values("cost")
            ax.plot(c["cost"], 100 * c["accuracy"], color=SERIES[i], linewidth=1.8, label=label)
    for name, v in res["policies"].items():
        ax.scatter([v["cost"]], [100 * v["accuracy"]], s=22, color=NEUTRAL, zorder=3)
        ax.annotate(name.replace("always_", ""), (v["cost"], 100 * v["accuracy"]), textcoords="offset points",
                    xytext=(4, 2), fontsize=6.5, color=INK2)
    ax.set_xscale("log")
    _style(ax, "Accuracy (%)", "Mean tokens per question (including signals)")
    ax.legend(frameon=False, fontsize=7)
    ax.set_title("Routing between thinking and translation (held-out language and items)", loc="left", fontsize=9)
    return _save(fig, out, "fig_router")
