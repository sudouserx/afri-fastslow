#!/usr/bin/env python3
"""One-day smoke test: does 'thinking slow' help equally across African languages?

For every AfriMGSM item in each language, runs three conditions with one model:
  fast          thinking OFF, greedy                (System 1 answer)
  fast_samples  thinking OFF, K samples             (router confidence signal)
  slow          thinking ON                         (System 2 answer)

Writes one JSONL row per generated sample to <out_dir>/generations/<mode>.jsonl.
Re-running the same command resumes: finished (lang, id) pairs are skipped.

Example:
  python run_experiment.py --model Qwen/Qwen3-8B --langs eng,amh,orm,hau,swa,yor \
      --out_dir results/qwen3-8b
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from typing import Dict, List, Set, Tuple

from fastslow.backends import MockBackend, VLLMBackend, mode_configs
from fastslow.data import load_items, parse_langs
from fastslow.parse import extract_answer, is_correct, split_thinking
from fastslow.prompts import INSTRUCTION, user_message


def get_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen3-8B",
                   help="HF model id. Must support a thinking on/off switch in its chat template "
                        "(enable_thinking), like the Qwen3 family.")
    p.add_argument("--langs", default="eng,amh,orm,hau,swa,yor", help="Comma list of AfriMGSM codes, or 'all'.")
    p.add_argument("--modes", default="fast,fast_samples,slow")
    p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int, default=None, help="Items per language (smoke test). Default: all 250.")
    p.add_argument("--out_dir", default="results/run")
    p.add_argument("--n_samples", type=int, default=5, help="K for fast_samples.")
    p.add_argument("--max_tokens_fast", type=int, default=1024)
    p.add_argument("--max_tokens_slow", type=int, default=12288)
    p.add_argument("--max_model_len", type=int, default=16384)
    p.add_argument("--tp", type=int, default=1, help="Tensor parallel size (= number of GPUs).")
    p.add_argument("--gpu_mem", type=float, default=0.90)
    p.add_argument("--dtype", default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--chunk_size", type=int, default=600,
                   help="Prompts per vLLM call; results are saved after each chunk.")
    p.add_argument("--backend", choices=["vllm", "mock"], default="vllm")
    p.add_argument("--dataset_path", default=None, help="Folder of {lang}.jsonl files instead of the HF hub.")
    return p.parse_args()


def done_keys(path: str) -> Set[Tuple[str, int]]:
    keys: Set[Tuple[str, int]] = set()
    if not os.path.exists(path):
        return keys
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # partial last line after a crash
            keys.add((row["lang"], row["id"]))
    return keys


def env_info() -> Dict:
    info = {"python": sys.version.split()[0], "platform": platform.platform()}
    try:
        import torch

        info["torch"] = torch.__version__
        if torch.cuda.is_available():
            info["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception:
        pass
    try:
        import vllm

        info["vllm"] = vllm.__version__
    except Exception:
        pass
    return info


def main():
    args = get_args()
    langs = parse_langs(args.langs)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    cfgs = mode_configs(args.n_samples, args.max_tokens_fast, args.max_tokens_slow)
    for m in modes:
        if m not in cfgs:
            raise SystemExit(f"Unknown mode {m}. Choose from {list(cfgs)}")
    if args.max_tokens_slow + 1024 > args.max_model_len:
        raise SystemExit("--max_model_len must exceed --max_tokens_slow by at least ~1024 (room for the prompt).")

    gen_dir = os.path.join(args.out_dir, "generations")
    os.makedirs(gen_dir, exist_ok=True)

    print(f"Loading AfriMGSM ({args.split}) for {langs} ...")
    items = load_items(langs, args.split, args.limit, args.dataset_path)
    print(f"  {len(items)} items")

    if args.backend == "mock":
        backend = MockBackend(seed=args.seed)
    else:
        backend = VLLMBackend(args.model, args.tp, args.max_model_len, args.gpu_mem, args.seed, args.dtype)

    # Item table (question token counts give tokenizer fertility per language).
    with open(os.path.join(args.out_dir, "items.jsonl"), "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps({"lang": it["lang"], "id": it["id"], "gold": it["gold"],
                                "question_tokens": backend.count_tokens(it["question"]),
                                "question_chars": len(it["question"])}, ensure_ascii=False) + "\n")

    meta_path = os.path.join(args.out_dir, "meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    meta.update({"args": vars(args), "model": "mock" if args.backend == "mock" else args.model, "instruction": INSTRUCTION,
                 "env": env_info(), "modes": {**meta.get("modes", {})}})

    for mode in modes:
        cfg = cfgs[mode]
        out_path = os.path.join(gen_dir, f"{mode}.jsonl")
        finished = done_keys(out_path)
        todo = [it for it in items if (it["lang"], it["id"]) not in finished]
        print(f"\n=== mode={mode} thinking={cfg.thinking} n={cfg.n} | {len(todo)} to do "
              f"({len(finished)} already done)")
        if not todo:
            continue

        t0 = time.time()
        gen_tokens = 0
        with open(out_path, "a", encoding="utf-8") as f:
            for start in range(0, len(todo), args.chunk_size):
                chunk = todo[start : start + args.chunk_size]
                prompts = [backend.build_prompt(user_message(it["question"]), cfg.thinking) for it in chunk]
                golds = [(it["lang"], it["id"], it["gold"]) for it in chunk]
                outs = backend.generate(prompts, cfg, golds)
                for it, out in zip(chunk, outs):
                    for s_idx, s in enumerate(out["samples"]):
                        thinking_text, answer_text, closed = split_thinking(s["text"])
                        if s.get("think_end_pos") is not None:
                            thinking_tokens = s["think_end_pos"] + 1
                        elif thinking_text:
                            thinking_tokens = backend.count_tokens(thinking_text)
                        else:
                            thinking_tokens = 0
                        thinking_tokens = min(thinking_tokens, s["n_tokens"])
                        pred, method = extract_answer(answer_text)
                        gen_tokens += s["n_tokens"]
                        row = {
                            "lang": it["lang"], "id": it["id"], "mode": mode, "sample": s_idx,
                            "gold": it["gold"], "pred": pred, "parse_method": method,
                            "correct": is_correct(pred, it["gold"]),
                            "prompt_tokens": out["prompt_tokens"],
                            "output_tokens": s["n_tokens"],
                            "thinking_tokens": thinking_tokens,
                            "answer_tokens": s["n_tokens"] - thinking_tokens,
                            "finish_reason": s["finish_reason"],
                            "truncated": s["finish_reason"] == "length" or not closed,
                            "mean_logprob": s["mean_logprob"],
                            "text": s["text"],
                        }
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                done = min(start + args.chunk_size, len(todo))
                el = time.time() - t0
                print(f"  [{mode}] {done}/{len(todo)} prompts | {gen_tokens:,} gen tokens | "
                      f"{gen_tokens / max(el, 1e-9):,.0f} tok/s | {el / 60:.1f} min")

        elapsed = time.time() - t0
        prev = meta["modes"].get(mode, {"seconds": 0.0, "gen_tokens": 0, "prompts": 0})
        meta["modes"][mode] = {
            "seconds": prev["seconds"] + elapsed,
            "gen_tokens": prev["gen_tokens"] + gen_tokens,
            "prompts": prev["prompts"] + len(todo),
        }
        json.dump(meta, open(meta_path, "w"), indent=2)

    json.dump(meta, open(meta_path, "w"), indent=2)
    print(f"\nDone. Generations in {gen_dir}. Next: python analyze.py --run_dir {args.out_dir}")
    if args.limit:
        print_extrapolation(meta, len(items), args.limit, langs)


def print_extrapolation(meta: Dict, n_items: int, limit: int, langs: List[str]):
    """After a --limit smoke run, estimate the full run's time."""
    full_items = 250 * len(langs)
    scale = full_items / max(n_items, 1)
    total = sum(m["seconds"] for m in meta["modes"].values()) * scale
    print(f"\nRough full-run estimate: ~{total / 3600:.1f} h for {full_items} items "
          f"(linear scaling from this {limit}-item/lang run; small runs under-use the GPU, "
          f"so the real run is usually faster).")


if __name__ == "__main__":
    main()
