"""vLLM backend (GPU)."""
from __future__ import annotations

from typing import Dict, List, Sequence

from ..config import ModelSpec
from .base import Backend, Completion, GenParams

MAX_LOGPROBS = 64


class VLLMBackend(Backend):
    def __init__(self, spec: ModelSpec, seed: int = 0):
        from vllm import LLM

        self.spec = spec
        self.think_close = spec.think_close
        kwargs = dict(
            model=spec.repo,
            revision=spec.revision,
            tensor_parallel_size=spec.tensor_parallel,
            max_model_len=spec.max_model_len,
            dtype=spec.dtype,
            gpu_memory_utilization=spec.gpu_memory_utilization,
            seed=seed,
            max_logprobs=MAX_LOGPROBS,
            enable_prefix_caching=True,
        )
        kwargs.update(spec.vllm_kwargs or {})
        self.llm = LLM(**kwargs)
        self.tok = self.llm.get_tokenizer()

    # ------------------------------------------------------------------ prompts
    def chat_prompt(self, message: str, thinking: bool) -> str:
        msgs = [{"role": "user", "content": message}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                            **{self.spec.thinking_switch: thinking})

    def single_token_id(self, text: str) -> int:
        ids = self.tok.encode(text, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"{text!r} is {len(ids)} tokens for {self.spec.id}")
        return ids[0]

    def count_tokens(self, text: str) -> int:
        return len(self.tok.encode(text, add_special_tokens=False))

    # --------------------------------------------------------------- generation
    @staticmethod
    def _sampling(p: GenParams):
        from vllm import SamplingParams

        kw = dict(n=1, temperature=p.temperature, max_tokens=p.max_tokens, skip_special_tokens=False,
                  include_stop_str_in_output=True, seed=p.seed)
        if p.temperature > 0:
            kw["top_p"] = p.top_p
            if p.top_k and p.top_k > 0:
                kw["top_k"] = p.top_k
        if p.stop:
            kw["stop"] = list(p.stop)
        if p.logprobs:
            kw["logprobs"] = 1
        return SamplingParams(**kw)

    def generate(self, prompts: Sequence[str], params: Sequence[GenParams]) -> List[Completion]:
        sps = [self._sampling(p) for p in params]
        outs = self.llm.generate(list(prompts), sps, use_tqdm=True)
        results = []
        for out, p in zip(outs, params):
            c = out.outputs[0]
            ids = list(c.token_ids)
            mean_lp = None
            if p.logprobs and c.logprobs:
                vals = [pos[t].logprob for t, pos in zip(ids, c.logprobs) if pos and t in pos]
                mean_lp = sum(vals) / len(vals) if vals else None
            finish = "length" if c.finish_reason == "length" else "stop"
            results.append(Completion(text=c.text, n_tokens=len(ids), finish_reason=finish, mean_logprob=mean_lp))
        return results

    def next_token_logprobs(self, prompts: Sequence[str], candidates: Sequence[int]) -> List[Dict[int, float]]:
        from vllm import SamplingParams

        sp = SamplingParams(n=1, temperature=0.0, max_tokens=1, logprobs=MAX_LOGPROBS)
        outs = self.llm.generate(list(prompts), sp, use_tqdm=True)
        cand = set(candidates)
        res = []
        for out in outs:
            first = out.outputs[0].logprobs[0] if out.outputs[0].logprobs else {}
            res.append({tid: lp.logprob for tid, lp in first.items() if tid in cand})
        return res
