"""Run all jobs of an experiment on the available GPUs.

The scheduler launches each job as a subprocess pinned to its GPUs. A job starts when all
jobs it ``needs`` have finished; among eligible jobs the lowest (tier, priority) goes first.
Jobs needing two GPUs wait until two are free. Finished jobs are recorded in
``<results>/_jobs`` so a restarted session continues where it stopped.

With ``max_hours`` set, a job is not started if its estimated duration (``est_hours`` in the
config, rescaled by the ratio of measured to estimated time of finished jobs) would end past
the limit.
"""
from __future__ import annotations

import os
import platform
import subprocess
import sys
import time
from typing import Dict, List, Optional

from .config import ExperimentConfig, JobSpec
from .io import ResultPaths, append_jsonl, read_json, write_json
from .sync import PeriodicSync


def _versions() -> Dict[str, str]:
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for mod in ("vllm", "torch", "transformers", "datasets"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            pass
    try:
        out["gpus"] = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                                      "--format=csv,noheader"], capture_output=True, text=True,
                                     timeout=20).stdout.strip().splitlines()
    except Exception:
        pass
    try:
        out["git_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                           timeout=10).stdout.strip()
    except Exception:
        pass
    return out


def write_manifest(cfg: ExperimentConfig, paths: ResultPaths, extra: Dict) -> None:
    write_json(paths.session("manifest.json"), {
        "experiment": cfg.name, "config": cfg.path, "config_fingerprint": cfg.fingerprint(),
        "models": {m: {"repo": s.repo, "revision": s.revision} for m, s in cfg.models.items()},
        "environment": _versions(), **extra,
    })


class Session:
    def __init__(self, cfg: ExperimentConfig, results_dir: str, gpus: List[str], *, smoke: bool = False,
                 limit: Optional[int] = None, max_hours: Optional[float] = None,
                 sync_repo: Optional[str] = None, sync_minutes: float = 30,
                 exclude_models: Optional[List[str]] = None, backend_override: Optional[str] = None,
                 poll_seconds: float = 10):
        self.cfg, self.gpus = cfg, list(gpus)
        self.paths = ResultPaths(results_dir)
        self.results_dir = results_dir
        self.smoke, self.limit, self.max_hours = smoke, limit, max_hours
        self.exclude = set(exclude_models or [])
        self.backend_override, self.poll = backend_override, poll_seconds
        self.sync = PeriodicSync(results_dir, sync_repo, f"{cfg.name}/{os.path.basename(os.path.normpath(results_dir))}",
                                 sync_minutes)
        self.status: Dict[str, str] = {}
        self.reason: Dict[str, str] = {}

    # ------------------------------------------------------------------ status
    def _log(self, event: str, **kw) -> None:
        append_jsonl(self.paths.session("events.jsonl"), [{"time": time.time(), "event": event, **kw}])
        print(f"[session] {event} " + " ".join(f"{k}={v}" for k, v in kw.items()), flush=True)

    def _initial_status(self) -> None:
        for job in self.cfg.jobs:
            marker = read_json(self.paths.job_marker(job.id))
            if marker and marker.get("status") == "done":
                self.status[job.id] = "done"
            elif job.model in self.exclude:
                self._skip(job, "model excluded")
            else:
                self.status[job.id] = "pending"

    def _skip(self, job: JobSpec, why: str) -> None:
        self.status[job.id] = "skipped"
        self.reason[job.id] = why
        self._log("skip", job=job.id, reason=why)

    def _scale(self) -> float:
        est = act = 0.0
        for job in self.cfg.jobs:
            m = read_json(self.paths.job_marker(job.id))
            if m and m.get("status") == "done" and job.est_hours and not m.get("smoke"):
                est += job.est_hours
                act += m["seconds"] / 3600
        return act / est if est > 0 else 1.0

    # --------------------------------------------------------------------- run
    def _command(self, job: JobSpec) -> List[str]:
        cmd = [sys.executable, "-m", "fastslow", "job", "--config", self.cfg.path, "--job", job.id,
               "--results", self.results_dir, "--models", self.cfg.models_path]
        if self.smoke:
            cmd.append("--smoke")
        if self.limit:
            cmd += ["--limit", str(self.limit)]
        if self.backend_override:
            cmd += ["--backend", self.backend_override]
        return cmd

    def run(self) -> Dict[str, str]:
        start = time.time()
        os.makedirs(self.paths.session("logs"), exist_ok=True)
        write_manifest(self.cfg, self.paths, {"started": start, "gpus": self.gpus, "smoke": self.smoke,
                                              "limit": self.limit, "max_hours": self.max_hours})
        self._initial_status()
        self.sync.start()
        free = list(self.gpus)
        running: Dict[str, tuple] = {}
        order = {j.id: i for i, j in enumerate(self.cfg.jobs)}

        while True:
            # finished jobs
            for jid, (proc, gpus, logf) in list(running.items()):
                if proc.poll() is None:
                    continue
                logf.close()
                marker = read_json(self.paths.job_marker(jid)) or {}
                ok = proc.returncode == 0 and marker.get("status") == "done"
                self.status[jid] = "done" if ok else "failed"
                if not ok:
                    self.reason[jid] = marker.get("error", f"exit code {proc.returncode}")
                self._log("finish", job=jid, status=self.status[jid], seconds=marker.get("seconds"))
                free.extend(gpus)
                del running[jid]
                self.sync.now(f"Job {jid} {self.status[jid]}")

            # propagate failures to dependants
            for job in self.cfg.jobs:
                if self.status[job.id] == "pending":
                    bad = [d for d in job.needs if self.status[d] in ("failed", "skipped")]
                    if bad:
                        self._skip(job, f"dependency {bad[0]} {self.status[bad[0]]}")

            # launch eligible jobs
            elapsed_h = (time.time() - start) / 3600
            eligible = sorted(
                (j for j in self.cfg.jobs if self.status[j.id] == "pending"
                 and all(self.status[d] == "done" for d in j.needs)),
                key=lambda j: (j.tier, j.priority, order[j.id]))
            for job in eligible:
                if job.gpus > len(self.gpus):
                    self._skip(job, f"needs {job.gpus} GPUs, {len(self.gpus)} available")
                    continue
                if self.max_hours and job.est_hours and not self.smoke:
                    projected = elapsed_h + job.est_hours * self._scale()
                    if projected > self.max_hours:
                        self._skip(job, f"projected end {projected:.1f} h exceeds max_hours {self.max_hours}")
                        continue
                if job.gpus > len(free):
                    if job.gpus > 1:
                        break  # hold free GPUs for the multi-GPU job instead of starting lower-priority work
                    continue
                gpus = [free.pop(0) for _ in range(job.gpus)]
                env = {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(gpus)}
                logf = open(self.paths.session(os.path.join("logs", f"{job.id}.log")), "a")
                proc = subprocess.Popen(self._command(job), env=env, stdout=logf, stderr=subprocess.STDOUT)
                running[job.id] = (proc, gpus, logf)
                self.status[job.id] = "running"
                self._log("start", job=job.id, gpus=",".join(gpus), tier=job.tier)

            if not running and not any(s == "pending" for s in self.status.values()):
                break
            if not running and not eligible:
                # pending jobs whose dependencies can never finish
                for job in self.cfg.jobs:
                    if self.status[job.id] == "pending":
                        self._skip(job, "dependencies not satisfiable")
                continue
            time.sleep(self.poll)

        self.sync.stop()
        summary = {"status": self.status, "reasons": self.reason, "hours": round((time.time() - start) / 3600, 2)}
        write_json(self.paths.session("summary.json"), summary)
        uploaded = self.sync.now("Final upload") if self.sync.repo_id else None
        self._print_summary(summary, uploaded)
        return self.status

    def _print_summary(self, summary: Dict, uploaded: Optional[bool]) -> None:
        print("\n=== Session summary ===")
        for job in self.cfg.jobs:
            st = summary["status"][job.id]
            why = summary["reasons"].get(job.id, "")
            print(f"  tier {job.tier}  {job.id:<22} {st:<8} {why}")
        print(f"  elapsed: {summary['hours']} h")
        if uploaded is True:
            print(f"Final upload complete ({self.sync.repo_id}). Results are safe; the machine can be stopped.")
        elif uploaded is False:
            print(f"Final upload FAILED. Copy {self.results_dir} off the machine before stopping it.")
        else:
            print(f"Results are in {self.results_dir}.")
