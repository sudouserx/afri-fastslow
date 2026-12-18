"""Small file helpers: JSONL with resume support, atomic JSON, result paths."""
from __future__ import annotations

import json
import os
import tempfile
from typing import Any, Dict, Iterable, Iterator, List, Optional, Set, Tuple


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # a partially written last line after an interruption
    return rows


def iter_jsonl(path: str) -> Iterator[Dict[str, Any]]:
    yield from read_jsonl(path)


def append_jsonl(path: str, rows: Iterable[Dict[str, Any]]) -> int:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    n = 0
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
        f.flush()
        os.fsync(f.fileno())
    return n


def completed_keys(path: str, n_samples: int = 1) -> Set[Tuple[str, int]]:
    """(lang, id) pairs that already have all their samples in ``path``."""
    counts: Dict[Tuple[str, int], int] = {}
    for r in iter_jsonl(path):
        key = (r["lang"], int(r["id"]))
        counts[key] = counts.get(key, 0) + 1
    return {k for k, c in counts.items() if c >= n_samples}


def done_samples(path: str) -> Dict[Tuple[str, int], Set[int]]:
    """Sample indices already written for each (lang, id)."""
    out: Dict[Tuple[str, int], Set[int]] = {}
    for r in iter_jsonl(path):
        out.setdefault((r["lang"], int(r["id"])), set()).add(int(r.get("sample", 0)))
    return out


def write_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path) or ".", suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)
    os.replace(tmp, path)


def read_json(path: str, default: Optional[Any] = None) -> Any:
    if not os.path.exists(path):
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class ResultPaths:
    """Layout of the results directory."""

    def __init__(self, root: str):
        self.root = root

    def task(self, owner: str, task_name: str) -> str:
        return os.path.join(self.root, owner, f"{task_name}.jsonl")

    def derived(self, name: str) -> str:
        return os.path.join(self.root, "derived", f"{name}.json")

    def job_marker(self, job_id: str) -> str:
        return os.path.join(self.root, "_jobs", f"{job_id}.json")

    def session(self, name: str) -> str:
        return os.path.join(self.root, "_session", name)

    def checks(self) -> str:
        return os.path.join(self.root, "checks", "data_flags.jsonl")

    def metrics(self, name: str) -> str:
        return os.path.join(self.root, "metrics", f"{name}.jsonl")
