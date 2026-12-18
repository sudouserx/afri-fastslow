"""Probes run with thinking off and greedy decoding.

* Comprehension probe: the model translates the question into English. The output is
  later scored against the human English question (chrF++, COMET-22, number transfer).
* Identification probe: (a) forced choice among listed languages, scored from the
  next-token log-probabilities of the option letters after an assistant prefill, with the
  option order shuffled per item; (b) a free-text answer mapped to a code.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List

from . import languages as L
from .backends.base import Backend, GenParams
from .conditions import _rng
from .parse import split_reasoning
from .prompts import CHOICE_PREFILL, choice_lid_message, free_lid_message, translate_message


def comprehension(backend: Backend, items: List[Dict[str, Any]], max_tokens: int) -> List[Dict[str, Any]]:
    prompts = [backend.chat_prompt(translate_message(it["question"]), thinking=False) for it in items]
    comps = backend.generate(prompts, [GenParams(temperature=0.0, max_tokens=max_tokens) for _ in items])
    rows = []
    for it, c in zip(items, comps):
        _, text = split_reasoning(c.text, backend.think_open, backend.think_close)
        rows.append({"type": "comprehension", "lang": it["lang"], "id": it["id"], "text_en": text.strip(),
                     "n_tokens": c.n_tokens, "truncated": c.finish_reason == "length"})
    return rows


def identification(backend: Backend, texts: List[Dict[str, Any]], seed: int,
                   free_max_tokens: int = 16) -> List[Dict[str, Any]]:
    """``texts``: dicts with source ('afrimgsm' or 'flores'), lang, id, text."""
    codes = list(L.LID_OPTIONS)
    prompts, orders, letter_sets = [], [], []
    for t in texts:
        order = codes[:]
        _rng(seed, "lid", t["source"], t["lang"], t["id"]).shuffle(order)
        msg, letters = choice_lid_message(t["text"], [L.LID_OPTIONS[c] for c in order])
        prompts.append(backend.chat_prompt(msg, thinking=False) + CHOICE_PREFILL)
        orders.append(order)
        letter_sets.append(letters)
    letter_ids = {l: backend.single_token_id(l) for l in letter_sets[0]} if texts else {}
    scores = backend.next_token_logprobs(prompts, list(letter_ids.values()))

    free_prompts = [backend.chat_prompt(free_lid_message(t["text"]), thinking=False) for t in texts]
    free = backend.generate(free_prompts, [GenParams(temperature=0.0, max_tokens=free_max_tokens) for _ in texts])

    rows = []
    for t, order, letters, sc, fr in zip(texts, orders, letter_sets, scores, free):
        logp = {code: sc.get(letter_ids[l], -math.inf) for code, l in zip(order, letters)}
        finite = [v for v in logp.values() if v > -math.inf]
        z = max(finite) if finite else 0.0
        denom = sum(math.exp(v - z) for v in finite) if finite else 1.0
        probs = {c: (math.exp(v - z) / denom if v > -math.inf else 0.0) for c, v in logp.items()}
        ranked = sorted(probs, key=probs.get, reverse=True)
        _, free_text = split_reasoning(fr.text, backend.think_open, backend.think_close)
        rows.append({
            "type": "lid", "source": t["source"], "lang": t["lang"], "id": t["id"],
            "pred_choice": ranked[0] if finite else None,
            "p_true": probs.get(t["lang"], 0.0),
            "top3": [[c, round(probs[c], 4)] for c in ranked[:3]],
            "coverage": len(finite) / len(order),
            "free_text": free_text.strip()[:80],
            "pred_free": L.parse_language_name(free_text),
        })
    return rows
