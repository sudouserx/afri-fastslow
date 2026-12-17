"""Small, dependency-free statistics helpers (numpy only)."""
from __future__ import annotations

from math import comb
from typing import Optional, Sequence, Tuple

import numpy as np


def paired_bootstrap_ci(a: Sequence[float], b: Sequence[float], n_boot: int = 2000,
                        alpha: float = 0.05, seed: int = 0) -> Tuple[float, float, float]:
    """Mean of (b - a) with a percentile bootstrap CI over paired items."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = b - a
    if len(d) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return float(d.mean()), float(lo), float(hi)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar test. b, c = discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def auroc(scores: Sequence[float], labels: Sequence[bool]) -> Optional[float]:
    """P(score of a positive > score of a negative), ties counted as 0.5."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=bool)
    mask = ~np.isnan(s)
    s, y = s[mask], y[mask]
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = s.argsort(kind="mergesort")
    ranks = np.empty(len(s), dtype=float)
    sorted_s = s[order]
    i = 0
    while i < len(s):  # average ranks for ties
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def ece(confidence: Sequence[float], correct: Sequence[bool], n_bins: int = 10) -> Optional[float]:
    """Expected calibration error. Discrete confidences (e.g. K-sample agreement)
    get one bin per distinct value when there are at most n_bins of them."""
    c = np.asarray(confidence, dtype=float)
    y = np.asarray(correct, dtype=float)
    mask = ~np.isnan(c)
    c, y = c[mask], y[mask]
    if len(c) == 0:
        return None
    uniq = np.unique(c)
    if len(uniq) <= n_bins:
        bins = [c == u for u in uniq]
    else:
        edges = np.linspace(0, 1, n_bins + 1)
        ids = np.clip(np.digitize(c, edges[1:-1]), 0, n_bins - 1)
        bins = [ids == k for k in range(n_bins)]
    total = 0.0
    for m in bins:
        if m.sum():
            total += m.sum() * abs(y[m].mean() - c[m].mean())
    return float(total / len(c))
