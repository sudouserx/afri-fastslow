"""Experiment and model configuration.

The whole study is declared in two YAML files:

* ``configs/experiment.yaml``: dataset, language groups, decoding budgets, derived-value
  rules (thinking budget, wrong-tag rule) and the list of jobs, each a sequence of tasks.
* ``configs/models.yaml``: Hugging Face repositories, revisions, parallelism and the
  decoding settings of every model.

Language lists may name groups with an ``@`` prefix, e.g. ``["@core", "eng"]``.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import yaml

from . import languages as L


@dataclass
class ModelSpec:
    id: str
    repo: str
    revision: Optional[str] = None
    backend: str = "vllm"
    tensor_parallel: int = 1
    max_model_len: int = 16384
    dtype: str = "bfloat16"
    gpu_memory_utilization: float = 0.90
    thinking_switch: str = "enable_thinking"
    think_close: str = "</think>"
    sampling: Dict[str, Dict[str, float]] = field(default_factory=dict)
    vllm_kwargs: Dict[str, Any] = field(default_factory=dict)

    def sampling_for(self, thinking: bool) -> Dict[str, float]:
        return dict(self.sampling["thinking" if thinking else "non_thinking"])


@dataclass
class JobSpec:
    id: str
    tier: int
    tasks: List[Dict[str, Any]]
    model: Optional[str] = None
    gpus: int = 1
    priority: int = 0
    needs: List[str] = field(default_factory=list)
    est_hours: Optional[float] = None


@dataclass
class ExperimentConfig:
    name: str
    seed: int
    dataset: Dict[str, Any]
    results_dir: str
    language_groups: Dict[str, List[str]]
    decoding: Dict[str, Any]
    derived: Dict[str, Any]
    flores: Dict[str, Any]
    nllb: Dict[str, Any]
    jobs: List[JobSpec]
    models: Dict[str, ModelSpec]
    path: str = ""
    raw: Dict[str, Any] = field(default_factory=dict)
    models_path: str = ""

    # ------------------------------------------------------------------ helpers
    def expand_langs(self, spec: List[str]) -> List[str]:
        out: List[str] = []
        for item in spec:
            if isinstance(item, str) and item.startswith("@"):
                group = item[1:]
                if group not in self.language_groups:
                    raise KeyError(f"Unknown language group {item!r}")
                out.extend(self.expand_langs(self.language_groups[group]))
            else:
                L.get(item)
                out.append(item)
        seen, uniq = set(), []
        for code in out:
            if code not in seen:
                seen.add(code)
                uniq.append(code)
        return uniq

    def job(self, job_id: str) -> JobSpec:
        for j in self.jobs:
            if j.id == job_id:
                return j
        raise KeyError(f"No job {job_id!r} in {self.path}")

    def fingerprint(self) -> str:
        blob = json.dumps(self.raw, sort_keys=True, default=str).encode()
        return hashlib.sha256(blob).hexdigest()[:12]


def _load_yaml(path: str) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_models(path: str) -> Dict[str, ModelSpec]:
    raw = _load_yaml(path)
    defaults = raw.get("defaults", {})
    models = {}
    for mid, spec in raw["models"].items():
        merged = copy.deepcopy(defaults)
        for k, v in spec.items():
            if isinstance(v, dict) and isinstance(merged.get(k), dict):
                merged[k] = {**merged[k], **v}
            else:
                merged[k] = v
        models[mid] = ModelSpec(id=mid, **merged)
    lock_path = os.path.splitext(path)[0] + ".lock.yaml"
    if os.path.exists(lock_path):
        lock = _load_yaml(lock_path) or {}
        for mid, rev in lock.get("revisions", {}).items():
            if mid in models and not models[mid].revision:
                models[mid].revision = rev
    return models


def load_config(path: str, models_path: Optional[str] = None) -> ExperimentConfig:
    raw = _load_yaml(path)
    base = os.path.dirname(os.path.abspath(path))
    mpath = models_path or raw.get("models_file", "models.yaml")
    if not os.path.isabs(mpath):
        mpath = os.path.abspath(mpath) if models_path else os.path.normpath(os.path.join(base, mpath))
    models = load_models(mpath)
    jobs = [JobSpec(**j) for j in raw["jobs"]]
    ids = [j.id for j in jobs]
    if len(ids) != len(set(ids)):
        raise ValueError("Job ids must be unique")
    for j in jobs:
        if j.model and j.model not in models:
            raise KeyError(f"Job {j.id} uses unknown model {j.model!r}")
        for dep in j.needs:
            if dep not in ids:
                raise KeyError(f"Job {j.id} needs unknown job {dep!r}")
        names = [t["name"] for t in j.tasks]
        if len(names) != len(set(names)):
            raise ValueError(f"Task names must be unique within job {j.id}")
    cfg = ExperimentConfig(
        name=raw["name"],
        seed=int(raw.get("seed", 0)),
        dataset=raw["dataset"],
        results_dir=raw.get("results_dir", "results"),
        language_groups=raw["language_groups"],
        decoding=raw["decoding"],
        derived=raw.get("derived", {}),
        flores=raw.get("flores", {}),
        nllb=raw.get("nllb", {}),
        jobs=jobs,
        models=models,
        path=os.path.abspath(path),
        raw=raw,
        models_path=mpath,
    )
    _check_task_paths(cfg)
    return cfg


def _check_task_paths(cfg: ExperimentConfig) -> None:
    """Two jobs must never write the same output file (they may run concurrently)."""
    owners: Dict[str, str] = {}
    for j in cfg.jobs:
        for t in j.tasks:
            key = f"{j.model or 'nllb'}/{t['name']}"
            if key in owners:
                raise ValueError(f"Output {key} is written by both {owners[key]} and {j.id}")
            owners[key] = j.id
