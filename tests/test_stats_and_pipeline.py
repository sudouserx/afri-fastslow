import os
import subprocess
import sys

import pandas as pd

from fastslow.stats import auroc, ece, mcnemar_exact, paired_bootstrap_ci

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIX = os.path.join(ROOT, "tests", "fixtures", "afrimgsm")


def test_auroc():
    assert auroc([0.1, 0.2, 0.8, 0.9], [False, False, True, True]) == 1.0
    assert auroc([0.5, 0.5], [False, True]) == 0.5
    assert auroc([1, 2], [True, True]) is None


def test_mcnemar():
    assert mcnemar_exact(0, 0) == 1.0
    assert abs(mcnemar_exact(6, 0) - 0.03125) < 1e-9


def test_ece_perfect():
    assert ece([1.0, 1.0, 0.0], [True, True, False]) == 0.0


def test_bootstrap():
    m, lo, hi = paired_bootstrap_ci([0, 0, 0, 0], [1, 1, 1, 1])
    assert m == lo == hi == 1.0


def test_mock_pipeline_end_to_end(tmp_path):
    out = tmp_path / "run"
    run = [sys.executable, "run_experiment.py", "--backend", "mock", "--dataset_path", FIX,
           "--langs", "eng,amh,swa", "--limit", "30", "--out_dir", str(out)]
    subprocess.run(run, cwd=ROOT, check=True, capture_output=True)
    # resume: nothing left to do
    res = subprocess.run(run, cwd=ROOT, check=True, capture_output=True, text=True)
    assert "0 to do" in res.stdout
    subprocess.run([sys.executable, "analyze.py", "--run_dir", str(out)], cwd=ROOT, check=True, capture_output=True)
    pl = pd.read_csv(out / "analysis" / "per_language.csv")
    assert list(pl["lang"]) == ["eng", "amh", "swa"]
    assert {"fast_acc", "slow_acc", "delta_pp", "slow_tokens_vs_ref"} <= set(pl.columns)
    assert (out / "analysis" / "REPORT.md").exists()
    assert (out / "analysis" / "fig3_routing.png").exists()
