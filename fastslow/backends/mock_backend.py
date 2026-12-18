"""Deterministic mock backend for tests and pipeline checks without a GPU.

It recognises the prompts this package builds and returns plausible, reproducible outputs:
reasoning blocks that respect token limits and stop strings, boxed answers whose accuracy
depends on a language marker such as ``[amh]`` in the question, translations, and
language-identification scores. Effects are synthetic and carry no empirical meaning.
"""
from __future__ import annotations

import hashlib
import math
import random
import re
from typing import Dict, List, Sequence

from ..parse import numbers_in
from .base import Backend, Completion, GenParams

_BASE = {"eng": 0.9, "en": 0.85, "fra": 0.8, "swa": 0.55, "amh": 0.35, "hau": 0.3, "orm": 0.25, "yor": 0.3}
_LANG_NAMES = {"eng": "English", "fra": "French", "amh": "Amharic", "orm": "Oromo", "hau": "Hausa",
               "swa": "Swahili", "yor": "Yoruba"}
_CONFUSED = {"orm": "amh"}  # the mock misidentifies Oromo as Amharic
_USER = "<|user|>"
_ASSIST = "<|assistant|thinking={}|>"


def _rng(*keys) -> random.Random:
    h = hashlib.sha256("|".join(map(str, keys)).encode()).hexdigest()
    return random.Random(int(h[:16], 16))


def _marker(text: str) -> str:
    m = re.search(r"\[([a-z]{2,3})\]", text)
    return m.group(1) if m else "none"


class MockBackend(Backend):
    think_close = "</think>"

    def __init__(self, model_id: str = "mock", seed: int = 0):
        self.model_id = model_id
        self.seed = seed

    def chat_prompt(self, message: str, thinking: bool) -> str:
        return f"{_USER}{message}{_ASSIST.format(int(thinking))}"

    def single_token_id(self, text: str) -> int:
        if len(text) != 1:
            raise ValueError("mock tokenizer: single characters only")
        return ord(text)

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _split(prompt: str):

        thinking = "thinking=1" in prompt
        tail = re.split(r"<\|assistant\|thinking=\d\|>", prompt, maxsplit=1)
        message = tail[0].replace(_USER, "")
        continuation = tail[1] if len(tail) > 1 else ""
        return message, thinking, continuation

    def _answer(self, message: str, thought: bool, rng: random.Random) -> (str, bool):
        lang = _marker(message)
        base = _BASE.get(lang, 0.2)
        p = min(0.98, base + (0.3 * base if thought else 0.0))
        gold = sum(numbers_in(message))
        ok = rng.random() < p
        val = gold if ok else gold + rng.choice([-2, -1, 1, 3, 7])
        return f"The answer is \\boxed{{{val:g}}}.", ok

    # --------------------------------------------------------------- interface
    def generate(self, prompts: Sequence[str], params: Sequence[GenParams]) -> List[Completion]:
        out = []
        for prompt, p in zip(prompts, params):
            rng = _rng(self.model_id, self.seed, prompt, p.seed)
            message, thinking, cont = self._split(prompt)
            if message.startswith("Translate the following text"):
                src = message.split("\n\n", 1)[1]
                lang = _marker(src)
                keep = _BASE.get(lang, 0.3) + 0.1
                words = [w for w in re.sub(r"\[[a-z]{2,3}\]", "", src).split() if rng.random() < keep or w[0].isdigit()]
                text = "[en] " + " ".join(words)
                out.append(Completion(text, len(text.split()), "stop"))
                continue
            if message.startswith("Which language is the following text written in? Answer with"):
                lang = _marker(message)
                name = _LANG_NAMES.get(_CONFUSED.get(lang, lang), "Unknown")
                out.append(Completion(name, 1, "stop"))
                continue
            if thinking and self.think_close not in cont:
                n = int(rng.uniform(40, 300) * (2.0 - _BASE.get(_marker(message), 0.2)))
                if n + 1 > p.max_tokens:
                    text = "<think> " + " ".join(["step"] * (p.max_tokens - 1))
                    out.append(Completion(text, p.max_tokens, "length"))
                else:
                    text = "<think> " + " ".join(["step"] * n) + " " + self.think_close
                    out.append(Completion(text, n + 2, "stop"))
                continue
            thought = thinking and "step" in cont
            ans, ok = self._answer(message, thought, rng)
            prefix = "" if thinking else "Let me compute. "
            text = prefix + ans
            lp = (-0.2 if ok else -0.7) + rng.gauss(0, 0.1) if p.logprobs else None
            n_tok = min(len(text.split()), p.max_tokens)
            out.append(Completion(text, n_tok, "stop", lp))
        return out

    def next_token_logprobs(self, prompts: Sequence[str], candidates: Sequence[int]) -> List[Dict[int, float]]:
        res = []
        for prompt in prompts:
            message, _, _ = self._split(prompt)
            rng = _rng(self.model_id, prompt)
            lang = _marker(message)
            target = _LANG_NAMES.get(_CONFUSED.get(lang, lang))
            letter_for = {}
            for m in re.finditer(r"\(([A-Z])\) ([^\n]+)", message):
                letter_for[m.group(2).strip()] = m.group(1)
            scores = {c: rng.uniform(-8, -3) for c in candidates}
            if target in letter_for:
                scores[ord(letter_for[target])] = math.log(0.8)
            res.append(scores)
        return res
