"""Execution of jobs and their tasks.

Task types
----------
generate             answers under an input condition and a thinking mode
comprehension_probe  the model's English translation of each question
lid_probe            language identification (forced choice and free text)
nllb_translate       NLLB-200 forward translation into English, or round trip back to source

Outputs are JSONL files under ``<results>/<model or 'nllb'>/<task name>.jsonl``. Every task
skips items already present, so an interrupted job resumes where it stopped.

Derived values
--------------
Budgets named in ``derived.budgets`` (e.g. ``B50``) are percentiles of thinking length in a
reference task, computed once and stored in ``<results>/derived/budgets.json``. The
wrong-language tag for each language follows ``derived.wrong_tag`` and is stored in
``<results>/derived/wrong_tags.json``.
"""
from __future__ import annotations

import collections
import math
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple

from . import data, languages as L
from .config import ExperimentConfig, JobSpec
from .conditions import build_question
from .generation import chunked, generate_answers
from .io import ResultPaths, append_jsonl, completed_keys, done_samples, read_json, read_jsonl, write_json
from .prompts import task_message


def _percentile(values: List[float], q: float) -> float:
    vals = sorted(values)
    if not vals:
        raise ValueError("no values")
    k = (len(vals) - 1) * q / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    return vals[lo] + (vals[hi] - vals[lo]) * (k - lo)


class Runner:
    def __init__(self, cfg: ExperimentConfig, results_dir: Optional[str] = None, *, smoke: bool = False,
                 limit: Optional[int] = None, backend_override: Optional[str] = None):
        self.cfg = cfg
        self.paths = ResultPaths(results_dir or cfg.results_dir)
        self.smoke = smoke
        self.limit = limit
        self.backend_override = backend_override
        self._backend = None
        self._backend_model: Optional[str] = None

    # ------------------------------------------------------------------ backend
    def backend(self, model_id: str):
        if self._backend_model != model_id:
            from .backends import load_backend

            if self._backend is not None:
                self._backend.close()
            self._backend = load_backend(self.cfg.models[model_id], self.cfg.seed, self.backend_override)
            self._backend_model = model_id
        return self._backend

    # ---------------------------------------------------------------- derived
    def budget_tokens(self, budget: Any) -> int:
        if isinstance(budget, int):
            return budget
        if budget == "full":
            return int(self.cfg.decoding["budgets"]["full"])
        spec = self.cfg.derived["budgets"][budget]
        path = self.paths.derived("budgets")
        stored = read_json(path, {}) or {}
        if budget in stored:
            return int(stored[budget]["tokens"])
        owner, task = spec["reference"].split("/")
        rows = [r for r in read_jsonl(self.paths.task(owner, task)) if r["lang"] in spec["langs"]]
        lengths = [r["thinking_tokens"] for r in rows]
        if len(lengths) < spec.get("min_rows", 20):
            if self.smoke:
                return int(self.cfg.decoding.get("smoke_budget", 256))
            raise RuntimeError(f"Budget {budget}: reference {spec['reference']} has {len(lengths)} rows")
        step = int(spec.get("round_to", 1))
        value = int(round(_percentile(lengths, spec["percentile"]) / step) * step)
        stored[budget] = {"tokens": value, "reference": spec["reference"], "langs": spec["langs"],
                          "percentile": spec["percentile"], "n": len(lengths),
                          "forced_stop_rows": sum(bool(r.get("forced_stop")) for r in rows)}
        write_json(path, stored)
        return value

    def wrong_tags(self) -> Dict[str, Dict[str, Any]]:
        path = self.paths.derived("wrong_tags")
        stored = read_json(path)
        if stored:
            return stored
        spec = self.cfg.derived["wrong_tag"]
        owner, task = spec["source"].split("/")
        rows = [r for r in read_jsonl(self.paths.task(owner, task)) if r.get("source") == "afrimgsm"]
        by_lang: Dict[str, List[Optional[str]]] = collections.defaultdict(list)
        for r in rows:
            by_lang[r["lang"]].append(r["pred_choice"])
        out = {}
        for lang, preds in by_lang.items():
            acc = sum(p == lang for p in preds) / len(preds)
            errors = collections.Counter(p for p in preds if p and p != lang)
            if acc >= spec["threshold"] or not errors:
                label, rule = spec["fallback"].get(lang), "fallback"
            else:
                label, rule = errors.most_common(1)[0][0], "most_frequent_error"
            if label:
                out[lang] = {"label": label, "name": L.LID_OPTIONS[label], "rule": rule,
                             "identification_accuracy": round(acc, 4), "n": len(preds)}
        write_json(path, out)
        return out

    def _translations(self, owner: str, task: str) -> Dict[Tuple[str, int], str]:
        return {(r["lang"], int(r["id"])): r["text_en"] for r in read_jsonl(self.paths.task(owner, task))}

    # ------------------------------------------------------------------- tasks
    def run_task(self, job: JobSpec, task: Dict[str, Any]) -> int:
        kind = task["type"]
        if kind == "generate":
            return self._generate(job, task)
        if kind == "comprehension_probe":
            return self._comprehension(job, task)
        if kind == "lid_probe":
            return self._lid(job, task)
        if kind == "nllb_translate":
            return self._nllb(task)
        raise ValueError(f"Unknown task type {kind!r}")

    def _items(self, lang: str, task: Dict[str, Any]) -> List[Dict[str, Any]]:
        return data.load_items(self.cfg.dataset, lang, limit=self.limit, first=task.get("first"))

    def _generate(self, job: JobSpec, task: Dict[str, Any]) -> int:
        model = job.model
        spec = self.cfg.models[model]
        dec = self.cfg.decoding
        name, cond = task["name"], task.get("condition", "native")
        mode, samples = task["mode"], int(task.get("samples", 1))
        greedy, fmt = bool(task.get("greedy", False)), task.get("format", "p0")
        budget_name = task.get("budget")
        budget = self.budget_tokens(budget_name) if mode == "budget" else None
        path = self.paths.task(model, name)
        written = done_samples(path)
        done = {k for k, v in written.items() if len(v) >= samples}

        translations: Dict[Tuple[str, int], str] = {}
        if cond == "nllb":
            translations = self._translations("nllb", task.get("source", "forward"))
        elif cond == "selftrans":
            translations = self._translations(model, task.get("source", "comprehension"))
        english = data.english_reference(self.cfg.dataset) if cond == "english" else {}
        wrong = self.wrong_tags() if cond == "tag_wrong" else {}

        units, missing = [], 0
        for lang in self.cfg.expand_langs(task["langs"]):
            for it in self._items(lang, task):
                if (lang, it["id"]) in done:
                    continue
                kw: Dict[str, Any] = {"seed": self.cfg.seed}
                if cond == "tag_correct":
                    kw["tag_name"] = L.get(lang).tag_name
                elif cond == "tag_wrong":
                    if lang not in wrong:
                        missing += 1
                        continue
                    kw["tag_name"] = wrong[lang]["name"]
                elif cond in ("nllb", "selftrans"):
                    if (lang, it["id"]) not in translations:
                        missing += 1
                        continue
                    kw["translation"] = translations[(lang, it["id"])]
                elif cond == "english":
                    kw["english"] = english[it["id"]]["question"]
                q = build_question(cond, it, **kw)
                for s in range(samples):
                    if s in written.get((lang, it["id"]), ()):
                        continue
                    units.append({
                        "type": "generation", "model": model, "task": name, "condition": cond, "format": fmt,
                        "mode": mode, "budget": budget_name, "budget_tokens": budget,
                        "decoding": "greedy" if greedy else "sampled", "lang": lang, "id": it["id"],
                        "sample": s, "gold": it["gold"],
                        "message": task_message(q["question"], q["preamble"], fmt),
                        "seed_key": (name, lang, it["id"], s),
                    })
        if missing:
            print(f"[{name}] {missing} items skipped: required input not available")
        if not units:
            return 0
        backend = self.backend(model)
        added = 0
        chunk = int(dec.get("chunk_size", 4000))
        # Keep the samples of an item together in one chunk (resume also handles partial items).
        step = max(samples, (chunk // samples) * samples)
        for block in chunked(units, step):
            rows = generate_answers(
                backend, block, mode=mode,
                sampling_off=spec.sampling_for(False), sampling_think=spec.sampling_for(True),
                off_max_tokens=int(dec["off_max_tokens"]), answer_max_tokens=int(dec["answer_max_tokens"]),
                budget_tokens=budget, forced_close=dec.get("forced_close", "\n</think>\n\n"),
                greedy=greedy, logprobs=bool(task.get("logprobs", False)), seed=self.cfg.seed)
            added += append_jsonl(path, rows)
            print(f"[{name}] {added}/{len(units)} generations")
        return added

    def _comprehension(self, job: JobSpec, task: Dict[str, Any]) -> int:
        from .probes import comprehension

        path = self.paths.task(job.model, task["name"])
        done = completed_keys(path)
        items = [it for lang in self.cfg.expand_langs(task["langs"]) for it in self._items(lang, task)
                 if (lang, it["id"]) not in done]
        if not items:
            return 0
        backend = self.backend(job.model)
        added = 0
        for block in chunked(items, int(self.cfg.decoding.get("chunk_size", 4000))):
            rows = comprehension(backend, block, int(self.cfg.decoding["probe_max_tokens"]))
            added += append_jsonl(path, [{"model": job.model, **r} for r in rows])
        return added

    def _lid(self, job: JobSpec, task: Dict[str, Any]) -> int:
        from .probes import identification

        path = self.paths.task(job.model, task["name"])
        done = {(r["source"], r["lang"], int(r["id"])) for r in read_jsonl(path)}
        texts = []
        for lang in self.cfg.expand_langs(task["langs"]):
            texts += [{"source": "afrimgsm", "lang": lang, "id": it["id"], "text": it["question"]}
                      for it in self._items(lang, task)]
        n_flores = int(self.limit or self.cfg.flores.get("n", 250))
        for lang in self.cfg.expand_langs(task.get("flores_langs", [])):
            texts += [{"source": "flores", **r} for r in data.load_flores(self.cfg.flores, lang, n_flores)]
        texts = [t for t in texts if (t["source"], t["lang"], t["id"]) not in done]
        if not texts:
            return 0
        backend = self.backend(job.model)
        added = 0
        for block in chunked(texts, int(self.cfg.decoding.get("chunk_size", 4000))):
            rows = identification(backend, block, self.cfg.seed)
            added += append_jsonl(path, [{"model": job.model, **r} for r in rows])
        return added

    def _nllb(self, task: Dict[str, Any]) -> int:
        direction = task.get("direction", "forward")
        path = self.paths.task("nllb", task["name"])
        done = completed_keys(path)
        items = []
        if direction == "forward":
            for lang in self.cfg.expand_langs(task["langs"]):
                if L.get(lang).nllb:
                    items += [it for it in self._items(lang, task) if (lang, it["id"]) not in done]
        else:  # round trip: translate the forward English output back into the source language
            fwd = read_jsonl(self.paths.task("nllb", task.get("source", "forward")))
            items = [{"lang": r["lang"], "id": r["id"], "question": r["text_en"]} for r in fwd
                     if (r["lang"], r["id"]) not in done]
        if not items:
            return 0
        if self.backend_override == "mock":
            from .translation import MockTranslator

            mt = MockTranslator(data.english_reference(self.cfg.dataset), self.cfg.seed)
            outputs = mt.translate_items(items, direction)
        else:
            from .translation import NLLBTranslator

            n = self.cfg.nllb
            mt = NLLBTranslator(n["model"], beams=int(n.get("beams", 4)), max_new_tokens=int(n.get("max_new_tokens", 512)),
                                batch_size=int(n.get("batch_size", 16)), revision=n.get("revision"))
            outputs = []
            by_lang = collections.defaultdict(list)
            for it in items:
                by_lang[it["lang"]].append(it)
            ordered = []
            for lang, its in by_lang.items():
                code = L.get(lang).nllb
                src, tgt = (code, "eng_Latn") if direction == "forward" else ("eng_Latn", code)
                outputs += mt.translate([it["question"] for it in its], src, tgt)
                ordered += its
            items = ordered
        key = "text_en" if direction == "forward" else "text_back"
        rows = [{"type": "nllb", "direction": direction, "lang": it["lang"], "id": it["id"], key: text,
                 "n_tokens": n_tok} for it, (text, n_tok) in zip(items, outputs)]
        return append_jsonl(path, rows)

    # --------------------------------------------------------------------- jobs
    def run_job(self, job: JobSpec) -> Dict[str, Any]:
        marker = {"job": job.id, "model": job.model, "status": "running", "started": time.time(),
                  "smoke": self.smoke, "tasks": {}}
        if job.model:
            marker["revision"] = self.cfg.models[job.model].revision
        write_json(self.paths.job_marker(job.id), marker)
        try:
            if job.model:
                t0 = time.time()
                b = self.backend(job.model)
                marker["load_seconds"] = round(time.time() - t0, 1)
                marker["thinking_switch_works"] = b.thinking_switch_works()
            for task in job.tasks:
                t0 = time.time()
                added = self.run_task(job, task)
                marker["tasks"][task["name"]] = {"type": task["type"], "rows_added": added,
                                                 "seconds": round(time.time() - t0, 1)}
                write_json(self.paths.job_marker(job.id), marker)
            marker["status"] = "done"
        except Exception as exc:  # recorded for the scheduler, then re-raised
            marker["status"] = "failed"
            marker["error"] = f"{type(exc).__name__}: {exc}"
            marker["traceback"] = traceback.format_exc()
            raise
        finally:
            marker["finished"] = time.time()
            marker["seconds"] = round(marker["finished"] - marker["started"], 1)
            write_json(self.paths.job_marker(job.id), marker)
        return marker
