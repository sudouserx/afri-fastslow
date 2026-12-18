"""Command-line interface: ``python -m fastslow <command>``.

Commands
  pin-models   resolve every model repository to a commit and write configs/models.lock.yaml
  check-data   automatic quality flags for the benchmark items (GlotLID, numbers, lengths)
  session      run all jobs of a config on the available GPUs (scheduler, resume, sync)
  smoke-check  evaluate a smoke-test session and list models that fail basic checks
  comet        score comprehension-probe and NLLB translations with COMET-22
  analyze      hypothesis tests, exploratory analyses, tables and figures
  dry-run      CPU end-to-end run with a small model on two items per language
  job          run one job (used internally by ``session``)
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import List, Optional


def _cfg(args):
    from .config import load_config

    return load_config(args.config, getattr(args, "models", None))


def _gpus(spec: Optional[str]) -> List[str]:
    if spec:
        return [g.strip() for g in spec.split(",") if g.strip()]
    env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env:
        return [g for g in env.split(",") if g]
    try:
        import subprocess

        out = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
                             capture_output=True, text=True, check=True).stdout
        return [l.strip() for l in out.splitlines() if l.strip()] or ["cpu"]
    except Exception:
        return ["cpu"]


def cmd_pin_models(args) -> int:
    import yaml
    from huggingface_hub import HfApi

    from .config import load_models

    models_path = args.models or os.path.join(os.path.dirname(args.config), "models.yaml")
    api, revisions = HfApi(), {}
    for mid, spec in load_models(models_path).items():
        if spec.backend == "mock":
            continue
        revisions[mid] = api.model_info(spec.repo).sha
        print(f"{mid:24s} {spec.repo} @ {revisions[mid]}")
    nllb = _cfg(args).nllb.get("model")
    extra = {"nllb": api.model_info(nllb).sha} if nllb else {}
    lock = {"revisions": revisions, **({"extra": extra} if extra else {})}
    out = os.path.splitext(models_path)[0] + ".lock.yaml"
    with open(out, "w") as f:
        yaml.safe_dump(lock, f, sort_keys=True)
    print(f"Wrote {out}")
    return 0


def cmd_check_data(args) -> int:
    from .checks import run_checks

    cfg = _cfg(args)
    langs = cfg.expand_langs(args.langs.split(",") if args.langs else ["@all"])
    n = run_checks(cfg.dataset, langs, args.results or cfg.results_dir)
    print(f"Wrote {n} item checks")
    return 0


def cmd_session(args) -> int:
    from .session import Session
    from .smoke import check, failed_models

    cfg = _cfg(args)
    results = args.results or (cfg.results_dir + ("_smoke" if args.smoke else ""))
    exclude = list(args.exclude or [])
    if args.exclude_failed:
        report = args.exclude_failed if os.path.isfile(args.exclude_failed) else \
            os.path.join(args.exclude_failed, "_session", "smoke_report.json")
        exclude += failed_models(report)
        print(f"Excluding models that failed the smoke test: {exclude or 'none'}")
    session = Session(cfg, results, _gpus(args.gpus), smoke=args.smoke,
                      limit=args.limit or (cfg.raw.get("smoke", {}).get("limit", 3) if args.smoke else None),
                      max_hours=args.max_hours, sync_repo=args.sync_repo, sync_minutes=args.sync_minutes,
                      exclude_models=exclude, backend_override=args.backend, poll_seconds=args.poll)
    status = session.run()
    if args.smoke:
        report = check(cfg, results)
        print(f"Smoke check: failing models = {report['failed_models'] or 'none'}")
    return 0 if all(s in ("done", "skipped") for s in status.values()) else 1


def cmd_smoke_check(args) -> int:
    from .smoke import check

    cfg = _cfg(args)
    report = check(cfg, args.results)
    print(f"Failing models: {report['failed_models'] or 'none'}")
    return 0


def cmd_job(args) -> int:
    from .tasks import Runner

    cfg = _cfg(args)
    runner = Runner(cfg, args.results, smoke=args.smoke, limit=args.limit, backend_override=args.backend)
    runner.run_job(cfg.job(args.job))
    return 0


def cmd_comet(args) -> int:
    from . import data
    from .metrics import run_comet

    cfg = _cfg(args)
    results = args.results or cfg.results_dir
    langs = cfg.expand_langs(["@all"])
    sources = {l: {it["id"]: it for it in data.load_items(cfg.dataset, l)} for l in langs}
    n = run_comet(results, sources, data.english_reference(cfg.dataset), gpus=args.gpus, batch_size=args.batch_size)
    print(f"Scored {n} translations")
    return 0


def cmd_analyze(args) -> int:
    from .analysis import run

    cfg = _cfg(args)
    results = args.results or cfg.results_dir
    out = args.out or os.path.join("outputs", os.path.basename(os.path.normpath(results)))
    run(cfg, results, out)
    print(f"Wrote {out}/RESULTS.md")
    return 0


def cmd_dry_run(args) -> int:
    """Smoke-run every job on CPU with a small model through the Transformers backend.

    Writes a derived config (all model ids mapped to ``--model``, a small NLLB checkpoint,
    one device per job) next to the results, then runs a smoke session with it.
    """
    import yaml

    from .config import _load_yaml
    from .session import Session
    from .config import load_config

    results = args.results or "results/dry_run"
    cfg_dir = os.path.join(results, "_config")
    os.makedirs(cfg_dir, exist_ok=True)
    src = load_config(args.config, args.models)
    raw = _load_yaml(args.config)
    models_raw = _load_yaml(src.models_path)
    for spec in models_raw["models"].values():
        spec.update({"repo": args.model, "backend": "hf", "tensor_parallel": 1})
        spec.pop("revision", None)
    raw["models_file"] = "models.yaml"
    raw["nllb"] = {**raw.get("nllb", {}), "model": args.nllb_model, "batch_size": 4}
    raw.setdefault("decoding", {})["budgets"] = {**raw["decoding"].get("budgets", {}), "full": args.full_budget}
    raw["decoding"]["off_max_tokens"] = min(raw["decoding"].get("off_max_tokens", 2048), args.max_tokens)
    raw["decoding"]["answer_max_tokens"] = min(raw["decoding"].get("answer_max_tokens", 512), args.max_tokens)
    raw["decoding"]["probe_max_tokens"] = min(raw["decoding"].get("probe_max_tokens", 1024), args.max_tokens)
    raw["flores"] = {**raw.get("flores", {}), "n": args.limit}
    for job in raw["jobs"]:
        job["gpus"] = 1
    with open(os.path.join(cfg_dir, "experiment.yaml"), "w") as f:
        yaml.safe_dump(raw, f, sort_keys=False)
    with open(os.path.join(cfg_dir, "models.yaml"), "w") as f:
        yaml.safe_dump(models_raw, f, sort_keys=False)
    cfg = load_config(os.path.join(cfg_dir, "experiment.yaml"))
    status = Session(cfg, results, ["cpu"], smoke=True, limit=args.limit, poll_seconds=2).run()
    return 0 if all(s in ("done", "skipped") for s in status.values()) else 1


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="fastslow", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    def add(name, fn, help_):
        s = sub.add_parser(name, help=help_)
        s.add_argument("--config", default="configs/experiment.yaml")
        s.add_argument("--models", default=None, help="models file (default: models_file in the config)")
        s.add_argument("--results", default=None, help="results directory (default: results_dir in the config)")
        s.set_defaults(fn=fn)
        return s

    add("pin-models", cmd_pin_models, "pin model revisions")
    s = add("check-data", cmd_check_data, "automatic item-quality flags")
    s.add_argument("--langs", default=None)

    s = add("session", cmd_session, "run all jobs")
    s.add_argument("--gpus", default=None, help="comma-separated GPU indices (default: all visible)")
    s.add_argument("--smoke", action="store_true", help="run every job on a few items per language")
    s.add_argument("--limit", type=int, default=None, help="items per language")
    s.add_argument("--max-hours", type=float, default=None, help="do not start jobs projected to end after this")
    s.add_argument("--sync-repo", default=None, help="Hugging Face dataset repo for periodic result upload")
    s.add_argument("--sync-minutes", type=float, default=30)
    s.add_argument("--exclude", nargs="*", default=None, help="model ids to skip")
    s.add_argument("--exclude-failed", default=None, help="smoke results dir (or report) whose failing models to skip")
    s.add_argument("--backend", default=None, choices=["vllm", "hf", "mock"], help="override every model's backend")
    s.add_argument("--poll", type=float, default=10)

    s = add("smoke-check", cmd_smoke_check, "evaluate a smoke session")
    s = add("job", cmd_job, argparse.SUPPRESS)
    s.add_argument("--job", required=True)
    s.add_argument("--smoke", action="store_true")
    s.add_argument("--limit", type=int, default=None)
    s.add_argument("--backend", default=None)

    s = add("comet", cmd_comet, "COMET-22 scores for translations")
    s.add_argument("--gpus", type=int, default=1)
    s.add_argument("--batch-size", type=int, default=64)

    s = add("analyze", cmd_analyze, "statistics, tables, figures")
    s.add_argument("--out", default=None)

    s = add("dry-run", cmd_dry_run, "CPU end-to-end check with a small model")
    s.add_argument("--model", default="Qwen/Qwen3-0.6B")
    s.add_argument("--nllb-model", default="facebook/nllb-200-distilled-600M")
    s.add_argument("--limit", type=int, default=2)
    s.add_argument("--max-tokens", type=int, default=256)
    s.add_argument("--full-budget", type=int, default=256)

    args = p.parse_args(argv)
    if args.command == "job" and not args.results:
        p.error("--results is required for job")
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
