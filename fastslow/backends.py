"""Generation backends.

VLLMBackend: the real one (needs a CUDA GPU).
MockBackend: produces synthetic outputs so the whole pipeline (runner -> analysis)
can be tested on a laptop with no GPU and no model download.
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass
class ModeConfig:
    name: str
    thinking: bool
    n: int
    temperature: float
    top_p: float
    top_k: int
    max_tokens: int
    logprobs: bool = False


def mode_configs(n_samples: int, max_tokens_fast: int, max_tokens_slow: int) -> Dict[str, ModeConfig]:
    """The three conditions.

    fast         : thinking off, greedy -> the System-1 answer we evaluate.
    fast_samples : thinking off, K samples -> self-consistency agreement, a cheap
                   router confidence signal (RQ2). Also gives a majority-vote baseline.
    slow         : thinking on -> the System-2 answer.
    Sampling settings for the sampled modes follow Qwen3's published recommendations
    (thinking: T=0.6, top_p=0.95, top_k=20; non-thinking: T=0.7, top_p=0.8, top_k=20).
    """
    return {
        "fast": ModeConfig("fast", False, 1, 0.0, 1.0, -1, max_tokens_fast, logprobs=True),
        "fast_samples": ModeConfig("fast_samples", False, n_samples, 0.7, 0.8, 20, max_tokens_fast),
        "slow": ModeConfig("slow", True, 1, 0.6, 0.95, 20, max_tokens_slow),
    }


# --------------------------------------------------------------------------- vLLM


class VLLMBackend:
    def __init__(self, model: str, tensor_parallel_size: int = 1, max_model_len: int = 16384,
                 gpu_memory_utilization: float = 0.90, seed: int = 0, dtype: str = "auto"):
        from vllm import LLM

        self.model_name = model
        self.llm = LLM(
            model=model,
            tensor_parallel_size=tensor_parallel_size,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            seed=seed,
            dtype=dtype,
        )
        self.tok = self.llm.get_tokenizer()
        ids = self.tok.convert_tokens_to_ids("</think>")
        unk = getattr(self.tok, "unk_token_id", None)
        self.think_end_id: Optional[int] = ids if isinstance(ids, int) and ids != unk else None
        self._warned_template = False

    def build_prompt(self, user_msg: str, thinking: bool) -> str:
        msgs = [{"role": "user", "content": user_msg}]
        try:
            return self.tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking
            )
        except TypeError:
            if not self._warned_template:
                print("[warn] chat template does not accept enable_thinking; "
                      "thinking on/off will NOT differ for this model.")
                self._warned_template = True
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def count_tokens(self, text: str) -> int:
        return len(self.tok.encode(text, add_special_tokens=False))

    def generate(self, prompts: List[str], cfg: ModeConfig, golds=None) -> List[dict]:
        from vllm import SamplingParams

        kwargs = dict(
            n=cfg.n,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            max_tokens=cfg.max_tokens,
            skip_special_tokens=False,  # keep <think>/</think> visible in text
        )
        if cfg.top_k and cfg.top_k > 0:
            kwargs["top_k"] = cfg.top_k
        if cfg.logprobs:
            kwargs["logprobs"] = 1
        params = SamplingParams(**kwargs)
        outputs = self.llm.generate(prompts, params, use_tqdm=True)

        results = []
        for out in outputs:
            samples = []
            for c in out.outputs:
                token_ids = list(c.token_ids)
                mean_lp = None
                if c.logprobs:
                    vals = []
                    for tid, lp_dict in zip(token_ids, c.logprobs):
                        lp = lp_dict.get(tid) if lp_dict else None
                        if lp is not None:
                            vals.append(lp.logprob)
                    mean_lp = sum(vals) / len(vals) if vals else None
                if mean_lp is None and getattr(c, "cumulative_logprob", None) is not None and token_ids:
                    mean_lp = c.cumulative_logprob / len(token_ids)
                think_end_pos = None
                if self.think_end_id is not None and self.think_end_id in token_ids:
                    think_end_pos = len(token_ids) - 1 - token_ids[::-1].index(self.think_end_id)
                samples.append({
                    "text": c.text,
                    "n_tokens": len(token_ids),
                    "finish_reason": c.finish_reason,
                    "mean_logprob": mean_lp,
                    "think_end_pos": think_end_pos,
                })
            results.append({"prompt_tokens": len(out.prompt_token_ids), "samples": samples})
        return results


# --------------------------------------------------------------------------- mock


class MockBackend:
    """Synthetic outputs with language-dependent accuracy and token costs.

    The numbers are invented; they only exist so analysis code paths get exercised.
    """

    model_name = "mock"
    P_FAST = {"eng": 0.85, "fra": 0.75, "swa": 0.55, "hau": 0.45, "yor": 0.40,
              "orm": 0.35, "amh": 0.35}
    GAIN = {"eng": 0.08, "fra": 0.08, "swa": 0.12, "hau": 0.10, "yor": 0.06,
            "orm": 0.04, "amh": 0.03}
    FERTILITY = {"eng": 1.0, "fra": 1.3, "swa": 1.6, "hau": 1.7, "yor": 2.2,
                 "orm": 2.0, "amh": 3.0}

    def __init__(self, seed: int = 0):
        self.seed = seed
        self.think_end_id = None

    def build_prompt(self, user_msg: str, thinking: bool) -> str:
        return f"[think={int(thinking)}]\n{user_msg}"

    def count_tokens(self, text: str) -> int:
        return max(1, len(text.split()))

    def _rng(self, *keys) -> random.Random:
        h = hashlib.sha256("|".join(map(str, (self.seed,) + keys)).encode()).hexdigest()
        return random.Random(int(h[:16], 16))

    def generate(self, prompts: List[str], cfg: ModeConfig, golds=None) -> List[dict]:
        results = []
        for i, prompt in enumerate(prompts):
            meta = golds[i]  # (lang, id, gold)
            lang, item_id, gold = meta
            p = self.P_FAST.get(lang, 0.45)
            fert = self.FERTILITY.get(lang, 2.0)
            # latent per-item difficulty shared by all modes
            difficulty = self._rng("difficulty", item_id).random()
            samples = []
            for s in range(cfg.n):
                r = self._rng(cfg.name, lang, item_id, s)
                if cfg.name == "fast":
                    ok = difficulty < p
                elif cfg.name == "fast_samples":
                    ok = difficulty < p + r.uniform(-0.15, 0.15)
                else:
                    ok = difficulty < p + self.GAIN.get(lang, 0.05) or (difficulty < p and r.random() > 0.05)
                pred = gold if ok else gold + r.choice([-3, -1, 1, 2, 10])
                if cfg.thinking:
                    n_think = int(r.uniform(400, 1600) * fert * (1.5 if not ok else 1.0))
                    truncated = n_think > cfg.max_tokens
                    n_think = min(n_think, cfg.max_tokens)
                    body = " ".join(["step"] * n_think)
                    text = f"<think>{body}" + ("" if truncated else f"</think>\nSo \\boxed{{{pred:g}}}")
                    n_tok = n_think + (0 if truncated else 6)
                    finish = "length" if truncated else "stop"
                else:
                    n_ans = int(r.uniform(60, 200) * fert)
                    text = " ".join(["w"] * n_ans) + f" \\boxed{{{pred:g}}}"
                    n_tok = n_ans + 2
                    finish = "stop"
                mean_lp = (-0.15 if ok else -0.45) + r.gauss(0, 0.12) - 0.05 * (fert - 1)
                samples.append({"text": text, "n_tokens": n_tok, "finish_reason": finish,
                                "mean_logprob": mean_lp if cfg.logprobs else None,
                                "think_end_pos": None})
            results.append({"prompt_tokens": int(80 * fert), "samples": samples})
        return results
