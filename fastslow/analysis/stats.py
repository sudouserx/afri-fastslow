"""Statistical helpers (numpy / statsmodels)."""
from __future__ import annotations

from math import comb, sqrt
from typing import Dict, Optional, Sequence

import numpy as np


def holm(pvalues: Dict[str, float]) -> Dict[str, float]:
    """Holm-Bonferroni adjusted p-values."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m, running, out = len(items), 0.0, {}
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def mde_paired(n: int, discordance: float, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest detectable difference in paired proportions (normal approximation)."""
    from scipy.stats import norm

    return (norm.ppf(1 - alpha / 2) + norm.ppf(power)) * sqrt(discordance / n)


def bootstrap(fixed: Dict[str, np.ndarray], sampled: Dict[str, np.ndarray], statistic,
              strata: Optional[Sequence[str]] = None, n_boot: int = 10000, seed: int = 0,
              batch: int = 500):
    """Two-level bootstrap: items (within strata), then samples within each resampled item.

    ``fixed``:   arrays of shape (n,), one value per item (e.g. a single thinking answer).
    ``sampled``: arrays of shape (n, k), k samples per item (e.g. answers with thinking off);
                 each is reduced to its per-item mean after resampling the k samples.
    ``statistic(F, S)`` receives dicts of arrays shaped (B, n) and returns shape (B,).
    Returns (point_estimate, bootstrap_draws).
    """
    rng = np.random.default_rng(seed)
    n = len(next(iter({**fixed, **sampled}.values())))
    point = float(statistic({k: v[None, :] for k, v in fixed.items()},
                            {k: v.mean(axis=1)[None, :] for k, v in sampled.items()})[0])
    groups = [np.arange(n)] if strata is None else \
        [np.flatnonzero(np.asarray(strata) == s) for s in np.unique(np.asarray(strata))]
    draws = []
    for start in range(0, n_boot, batch):
        b = min(batch, n_boot - start)
        idx = np.concatenate([g[rng.integers(0, len(g), (b, len(g)))] for g in groups], axis=1)
        F = {k: v[idx] for k, v in fixed.items()}
        S = {}
        for k, m in sampled.items():
            kk = m.shape[1]
            j = rng.integers(0, kk, (b, idx.shape[1], kk))
            S[k] = m[idx[..., None], j].mean(axis=-1)
        draws.append(statistic(F, S))
    return point, np.concatenate(draws)


def summarize(point: float, boots: np.ndarray, alpha: float = 0.05, direction: str = "two-sided",
              margin: Optional[float] = None) -> Dict[str, float]:
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    res = {"estimate": float(point), "ci_low": float(lo), "ci_high": float(hi)}
    if direction == "greater":
        res["p"] = float((np.sum(boots <= 0) + 1) / (len(boots) + 1))
    else:
        res["p"] = float(min(1.0, 2 * (min(np.sum(boots <= 0), np.sum(boots >= 0)) + 1) / (len(boots) + 1)))
    if margin is not None:  # TOST via the (1 - 2 alpha) interval
        lo90, hi90 = np.quantile(boots, [alpha, 1 - alpha])
        res.update({"tost_low": float(lo90), "tost_high": float(hi90),
                    "equivalent": bool(lo90 > -margin and hi90 < margin)})
    return res


def cluster_logit(df, formula: str, groups: str) -> Dict[str, Dict[str, float]]:
    """Binomial GLM with cluster-robust standard errors; coefficient table as a dict."""
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    model = smf.glm(formula, data=df, family=sm.families.Binomial())
    fit = model.fit(cov_type="cluster", cov_kwds={"groups": df[groups].astype("category").cat.codes})
    ci = fit.conf_int()
    return {name: {"coef": float(fit.params[name]), "se": float(fit.bse[name]), "z": float(fit.tvalues[name]),
                   "p_two_sided": float(fit.pvalues[name]), "ci_low": float(ci.loc[name, 0]),
                   "ci_high": float(ci.loc[name, 1])} for name in fit.params.index}
