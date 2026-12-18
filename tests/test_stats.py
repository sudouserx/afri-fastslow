import numpy as np

from fastslow.analysis.stats import bootstrap, holm, mcnemar_exact, summarize


def test_holm():
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert np.isclose(adj["a"], 0.03) and np.isclose(adj["c"], 0.06) and np.isclose(adj["b"], 0.06)


def test_mcnemar():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(10, 0) < 0.01


def test_bootstrap_recovers_known_difference():
    rng = np.random.default_rng(0)
    n = 400
    a = (rng.random((n, 4)) < 0.3).astype(float)          # sampled arm, 4 samples per item
    b = (rng.random(n) < 0.6).astype(float)               # single-answer arm
    stat = lambda F, S: (F["b"] - S["a"]).mean(axis=1)
    point, draws = bootstrap({"b": b}, {"a": a}, stat, n_boot=2000, seed=1)
    assert np.isclose(point, b.mean() - a.mean())
    r = summarize(point, draws, direction="greater")
    assert r["ci_low"] < point < r["ci_high"] and r["p"] < 0.001


def test_equivalence_flag():
    draws = np.random.default_rng(0).normal(0.0, 0.01, 5000)
    assert summarize(0.0, draws, margin=0.05)["equivalent"]
    assert not summarize(0.0, draws * 10, margin=0.05)["equivalent"]
