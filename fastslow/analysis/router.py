"""Offline routing between thinking modes and translated input (exploratory).

For every item the outcome of each action is already recorded, so a router can be
evaluated exactly. Actions: thinking off, B50, full, NLLB input with thinking off, NLLB
input with B50. One logistic model per action predicts correctness from signals available
before choosing; the router picks the action maximising P(correct) - lambda * cost.

Splits hold out a language and half of the items at once, so no problem appears on both
the training and the test side (items are parallel across languages).
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

ACTIONS = [
    ("off", "native", "off"),
    ("B50", "native", "B50"),
    ("full", "native", "full"),
    ("nllb_off", "nllb", "off"),
    ("nllb_B50", "nllb", "B50"),
]
FEATURES_ALL = ["logprob", "agreement", "lid_p_true", "roundtrip_chrf"]
FEATURES_FASTSLOW = ["logprob", "agreement"]


def build_table(gen: pd.DataFrame, lid: pd.DataFrame, nllb: pd.DataFrame, model: str, langs: List[str]) -> pd.DataFrame:
    g = gen[(gen["model"] == model) & (gen["format"] == "p0") & gen["lang"].isin(langs)]
    tab = None
    for name, cond, level in ACTIONS:
        sel = g[(g["condition"] == cond) & (g["level"] == level)]
        if level == "off":
            sel = sel[(sel["decoding"] == "sampled") & (sel["sample"] == 0)]
        a = sel.set_index(["lang", "id"])[["correct", "thinking_tokens", "answer_tokens"]]
        a = pd.DataFrame({f"y_{name}": a["correct"], f"cost_{name}": a["thinking_tokens"] + a["answer_tokens"]})
        tab = a if tab is None else tab.join(a, how="inner")
    if tab is None or tab.empty:
        return pd.DataFrame()
    off = g[(g["condition"] == "native") & (g["level"] == "off") & (g["decoding"] == "sampled")]
    first = off[off["sample"] == 0].set_index(["lang", "id"])
    agree = off.groupby(["lang", "id"]).apply(
        lambda s: float((s["pred"] == s.loc[s["sample"].idxmin(), "pred"]).mean()))
    tab = tab.join(pd.DataFrame({"logprob": first["mean_logprob"], "agreement": agree,
                                 "off_samples_cost": off.groupby(["lang", "id"])["answer_tokens"].sum()}), how="inner")
    if not lid.empty:
        p = lid[(lid["model_id"] == model) & (lid["source"] == "afrimgsm")].set_index(["lang", "id"])["p_true"]
        tab = tab.join(p.rename("lid_p_true"), how="left")
    if not nllb.empty:
        n = nllb.set_index(["lang", "id"])
        tab = tab.join(n[[c for c in ("roundtrip_chrf", "nllb_tokens") if c in n.columns]], how="left")
        if "nllb_tokens" in tab:
            for name, cond, _ in ACTIONS:
                if cond == "nllb":
                    tab[f"cost_{name}"] = tab[f"cost_{name}"] + tab["nllb_tokens"].fillna(0)
    return tab.reset_index()


def _fit_predict(train: pd.DataFrame, test: pd.DataFrame, features: List[str], actions: List[str]) -> Dict[str, np.ndarray]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    feats = [f for f in features if f in train.columns]
    xtr = train[feats].fillna(train[feats].mean()).to_numpy()
    xte = test[feats].fillna(train[feats].mean()).to_numpy()
    out = {}
    for a in actions:
        y = train[f"y_{a}"].to_numpy()
        if len(np.unique(y)) < 2:
            out[a] = np.full(len(test), float(y.mean()))
            continue
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        clf.fit(xtr, y)
        out[a] = clf.predict_proba(xte)[:, 1]
    return out


def evaluate(tab: pd.DataFrame, lambdas: np.ndarray, seed: int = 0) -> Dict[str, Any]:
    """Leave-one-language-out x item halves; returns accuracy/cost curves and fixed policies."""
    names = [a[0] for a in ACTIONS]
    langs = sorted(tab["lang"].unique())
    ids = np.sort(tab["id"].unique())
    halves = [set(ids[: len(ids) // 2]), set(ids[len(ids) // 2 :])]
    curves = {"comprehension_aware": [], "fast_slow": []}
    policy = {f"always_{a}": [] for a in names}
    policy["oracle"] = []
    for held in langs:
        for h in range(2):
            train = tab[(tab["lang"] != held) & (~tab["id"].isin(halves[h]))]
            test = tab[(tab["lang"] == held) & (tab["id"].isin(halves[h]))]
            if train.empty or test.empty:
                continue
            for a in names:
                policy[f"always_{a}"].append((test[f"y_{a}"].mean(), test[f"cost_{a}"].mean(), len(test)))
            ys = test[[f"y_{a}" for a in names]].to_numpy()
            cs = test[[f"cost_{a}" for a in names]].to_numpy()
            pick = np.where(ys.max(1) > 0, np.argmin(np.where(ys > 0, cs, np.inf), 1), np.argmin(cs, 1))
            policy["oracle"].append((ys[np.arange(len(test)), pick].mean(), cs[np.arange(len(test)), pick].mean(), len(test)))
            for router, feats, acts in (("comprehension_aware", FEATURES_ALL, names),
                                        ("fast_slow", FEATURES_FASTSLOW, ["off", "B50", "full"])):
                probs = _fit_predict(train, test, feats, acts)
                P = np.stack([probs[a] for a in acts], 1)
                Y = test[[f"y_{a}" for a in acts]].to_numpy()
                C = test[[f"cost_{a}" for a in acts]].to_numpy()
                # Both routers read the agreement of the thinking-off samples, so they always pay
                # for those samples; choosing "off" then costs nothing extra.
                signal = test["off_samples_cost"].to_numpy()
                C_real = signal[:, None] + np.where(np.array(acts)[None, :] == "off", 0, C)
                for lam in lambdas:
                    k = np.argmax(P - lam * C_real / 1000.0, 1)
                    curves[router].append((lam, Y[np.arange(len(test)), k].mean(),
                                           C_real[np.arange(len(test)), k].mean(), len(test)))

    def pool(entries):
        arr = np.array(entries, dtype=float)
        w = arr[:, -1]
        return float((arr[:, 0] * w).sum() / w.sum()), float((arr[:, 1] * w).sum() / w.sum())

    res: Dict[str, Any] = {"policies": {k: dict(zip(("accuracy", "cost"), pool(v))) for k, v in policy.items() if v}}
    for router, entries in curves.items():
        if not entries:
            continue
        df = pd.DataFrame(entries, columns=["lambda", "accuracy", "cost", "n"])
        df["wacc"], df["wcost"] = df["accuracy"] * df["n"], df["cost"] * df["n"]
        agg = df.groupby("lambda")[["wacc", "wcost", "n"]].sum()
        res[router] = pd.DataFrame({"lambda": agg.index, "accuracy": agg["wacc"] / agg["n"],
                                    "cost": agg["wcost"] / agg["n"]}).reset_index(drop=True)
    return res
