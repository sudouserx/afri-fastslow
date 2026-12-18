"""Checks on a smoke-test session (every job run on a few items per language).

A model passes when all of its jobs finished, its chat template switches thinking on and
off, and its outputs meet basic structural thresholds. The report lists failing models,
which a full session can exclude with ``--exclude-failed``.
"""
from __future__ import annotations

import collections
import os
from typing import Any, Dict, List

from .config import ExperimentConfig
from .io import ResultPaths, read_json, read_jsonl, write_json

THRESHOLDS = {"answer_parsed": 0.5, "thinking_present": 0.9, "lid_letters_found": 0.9, "translation_nonempty": 0.9}


def check(cfg: ExperimentConfig, results_dir: str) -> Dict[str, Any]:
    paths = ResultPaths(results_dir)
    issues: Dict[str, List[str]] = collections.defaultdict(list)
    seen_models = set()
    for job in cfg.jobs:
        owner = job.model or "nllb"
        seen_models.add(owner)
        marker = read_json(paths.job_marker(job.id))
        if not marker:
            issues[owner].append(f"{job.id}: not run")
            continue
        if marker.get("status") != "done":
            issues[owner].append(f"{job.id}: {marker.get('status')} ({marker.get('error', '')})")
            continue
        if job.model and marker.get("thinking_switch_works") is False:
            issues[owner].append(f"{job.id}: chat template ignores the thinking switch")
        for task in job.tasks:
            rows = read_jsonl(paths.task(owner, task["name"]))
            if not rows:
                issues[owner].append(f"{job.id}/{task['name']}: no output")
                continue
            kind = task["type"]
            if kind == "generate":
                parsed = sum(r["parse_method"] != "none" for r in rows) / len(rows)
                if parsed < THRESHOLDS["answer_parsed"]:
                    issues[owner].append(f"{task['name']}: answers parsed {parsed:.0%}")
                if task["mode"] == "budget":
                    present = sum(r["thinking_tokens"] > 0 for r in rows) / len(rows)
                    if present < THRESHOLDS["thinking_present"]:
                        issues[owner].append(f"{task['name']}: reasoning present {present:.0%}")
            elif kind == "lid_probe":
                found = sum(r["coverage"] >= 1.0 for r in rows) / len(rows)
                if found < THRESHOLDS["lid_letters_found"]:
                    issues[owner].append(f"{task['name']}: option letters scored {found:.0%}")
            elif kind == "comprehension_probe":
                ok = sum(bool(r["text_en"]) for r in rows) / len(rows)
                if ok < THRESHOLDS["translation_nonempty"]:
                    issues[owner].append(f"{task['name']}: non-empty translations {ok:.0%}")
    report = {"models": {m: {"pass": not issues.get(m), "issues": issues.get(m, [])} for m in sorted(seen_models)}}
    report["failed_models"] = [m for m, r in report["models"].items() if not r["pass"]]
    write_json(paths.session("smoke_report.json"), report)
    print("\n=== Smoke test ===")
    for m, r in report["models"].items():
        print(f"  {m:<20} {'PASS' if r['pass'] else 'FAIL'}")
        for i in r["issues"]:
            print(f"      - {i}")
    return report


def failed_models(report_path: str) -> List[str]:
    if not os.path.exists(report_path):
        raise FileNotFoundError(report_path)
    return list(read_json(report_path).get("failed_models", []))
