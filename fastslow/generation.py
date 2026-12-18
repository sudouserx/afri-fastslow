"""Answer generation under a thinking mode.

Two modes are used:

* ``off``    thinking disabled through the chat template; ``samples`` independent
             answers per item (each with its own seed), or one greedy answer.
* ``budget`` thinking enabled and capped at ``budget_tokens`` with budget forcing
             (Muennighoff et al., 2025): generation stops at the end-of-thinking tag or at
             the cap; if the cap is reached, the end-of-thinking tag is appended. A second
             pass then generates the answer. Every item therefore receives an answer, and
             ``forced_stop`` records whether thinking was cut.
"""
from __future__ import annotations

import hashlib
from typing import Any, Dict, Iterable, List, Optional

from .backends.base import Backend, GenParams
from .parse import extract_answer, is_correct, split_reasoning


def item_seed(base: int, *keys) -> int:
    h = hashlib.sha256(":".join(map(str, (base,) + keys)).encode()).hexdigest()
    return int(h[:8], 16)


def _params(sampling: Dict[str, float], max_tokens: int, seed: int, greedy: bool = False,
            stop: Optional[List[str]] = None, logprobs: bool = False) -> GenParams:
    if greedy:
        return GenParams(temperature=0.0, max_tokens=max_tokens, stop=stop or [], seed=seed, logprobs=logprobs)
    return GenParams(temperature=float(sampling["temperature"]), top_p=float(sampling.get("top_p", 1.0)),
                     top_k=int(sampling.get("top_k", -1)), max_tokens=max_tokens, stop=stop or [],
                     seed=seed, logprobs=logprobs)


def generate_answers(
    backend: Backend,
    units: List[Dict[str, Any]],
    *,
    mode: str,
    sampling_off: Dict[str, float],
    sampling_think: Dict[str, float],
    off_max_tokens: int,
    answer_max_tokens: int,
    budget_tokens: Optional[int] = None,
    forced_close: str = "\n</think>\n\n",
    greedy: bool = False,
    logprobs: bool = False,
    seed: int = 0,
) -> List[Dict[str, Any]]:
    """Generate one answer per unit.

    Each unit is a dict with ``message`` (the user message), ``gold``, ``seed_key`` (a tuple
    identifying item and sample) and any metadata to copy into the output row.
    """
    if mode == "off":
        prompts = [backend.chat_prompt(u["message"], thinking=False) for u in units]
        params = [_params(sampling_off, off_max_tokens, item_seed(seed, *u["seed_key"]), greedy=greedy,
                          logprobs=logprobs) for u in units]
        comps = backend.generate(prompts, params)
        rows = []
        for u, prompt, c in zip(units, prompts, comps):
            _, answer = split_reasoning(c.text, backend.think_open, backend.think_close)
            pred, method = extract_answer(answer)
            rows.append(_row(u, backend, prompt, pred, method, thinking_tokens=0, answer_tokens=c.n_tokens,
                             forced_stop=False, answer_truncated=c.finish_reason == "length",
                             mean_logprob=c.mean_logprob, text=c.text))
        return rows

    if mode != "budget":
        raise ValueError(f"Unknown mode {mode!r}")
    if not budget_tokens:
        raise ValueError("budget mode requires budget_tokens")

    close = backend.think_close
    prompts = [backend.chat_prompt(u["message"], thinking=True) for u in units]
    p1 = [_params(sampling_think, budget_tokens, item_seed(seed, *u["seed_key"], "think"), stop=[close])
          for u in units]
    thoughts = backend.generate(prompts, p1)

    continuations, forced = [], []
    for prompt, t in zip(prompts, thoughts):
        natural = t.finish_reason == "stop" and t.text.rstrip().endswith(close)
        forced.append(not natural)
        continuations.append(prompt + t.text + ("\n\n" if natural else forced_close))
    p2 = [_params(sampling_think, answer_max_tokens, item_seed(seed, *u["seed_key"], "answer"),
                  logprobs=logprobs) for u in units]
    answers = backend.generate(continuations, p2)

    rows = []
    for u, prompt, t, f, a in zip(units, prompts, thoughts, forced, answers):
        pred, method = extract_answer(split_reasoning(a.text, backend.think_open, close)[1])
        text = t.text + ("\n\n" if not f else forced_close) + a.text
        rows.append(_row(u, backend, prompt, pred, method, thinking_tokens=t.n_tokens, answer_tokens=a.n_tokens,
                         forced_stop=f, answer_truncated=a.finish_reason == "length",
                         mean_logprob=a.mean_logprob, text=text))
    return rows


def _row(u, backend, prompt, pred, method, **kw) -> Dict[str, Any]:
    meta = {k: v for k, v in u.items() if k not in ("message", "seed_key")}
    return {
        **meta,
        "pred": pred,
        "parse_method": method,
        "correct": is_correct(pred, u.get("gold")),
        "prompt_tokens": backend.count_tokens(prompt),
        **kw,
    }


def chunked(seq: List[Any], size: int) -> Iterable[List[Any]]:
    for i in range(0, len(seq), size):
        yield seq[i : i + size]
