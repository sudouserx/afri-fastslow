"""End to end: smoke session, full session, resume and analysis, using the mock backend
on synthetic fixtures and the real experiment configuration."""
import json
import os

from fastslow.__main__ import main
from fastslow.config import load_config
from fastslow.io import read_jsonl


def _session(cfg_path, results, *extra):
    return main(["session", "--config", cfg_path, "--results", results, "--gpus", "0,1",
                 "--backend", "mock", "--poll", "0.2", *extra])


def test_smoke_full_resume_analyze(mock_config, tmp_path):
    cfg = load_config(mock_config)
    smoke, full = str(tmp_path / "smoke"), str(tmp_path / "main")

    assert _session(mock_config, smoke, "--smoke") == 0
    report = json.load(open(os.path.join(smoke, "_session", "smoke_report.json")))
    assert report["failed_models"] == []
    assert len(read_jsonl(os.path.join(smoke, "qwen3-8b", "native_off.jsonl"))) == 3 * 7 * 4

    assert _session(mock_config, full, "--exclude-failed", smoke) == 0
    for job in cfg.jobs:
        assert json.load(open(os.path.join(full, "_jobs", f"{job.id}.json")))["status"] == "done"
    native_off = read_jsonl(os.path.join(full, "qwen3-8b", "native_off.jsonl"))
    assert len(native_off) == 25 * 7 * 4
    budgets = json.load(open(os.path.join(full, "derived", "budgets.json")))
    assert budgets["B50"]["n"] == 25 and budgets["B50"]["tokens"] % 64 == 0

    # Resume: a second run adds nothing.
    sizes = {f: os.path.getsize(os.path.join(full, "qwen3-8b", f)) for f in os.listdir(os.path.join(full, "qwen3-8b"))}
    assert _session(mock_config, full) == 0
    assert sizes == {f: os.path.getsize(os.path.join(full, "qwen3-8b", f)) for f in sizes}

    # Interrupted task: drop the second half of a file and its job marker; the rerun fills it exactly.
    path = os.path.join(full, "qwen3-8b", "tag_placebo_off.jsonl")
    rows = open(path).read().splitlines()
    with open(path, "w") as f:
        f.write("\n".join(rows[: len(rows) // 2 + 1]) + "\n")
    os.remove(os.path.join(full, "_jobs", "q8_native.json"))
    assert _session(mock_config, full) == 0
    keys = [(r["lang"], r["id"], r["sample"]) for r in read_jsonl(path)]
    assert len(keys) == len(set(keys)) == len(rows)

    out = str(tmp_path / "out")
    assert main(["analyze", "--config", mock_config, "--results", full, "--out", out]) == 0
    res = json.load(open(os.path.join(out, "results.json")))
    for h in ("H1", "H2", "H3", "H4"):
        assert res[h]["status"] == "ok", (h, res[h].get("status"))
    assert os.path.exists(os.path.join(out, "figures", "fig_comprehension_vs_gain.pdf"))
    assert os.path.exists(os.path.join(out, "tables", "main_results.tex"))
