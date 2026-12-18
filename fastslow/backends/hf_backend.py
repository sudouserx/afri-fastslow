"""Hugging Face Transformers backend, used for CPU dry runs with small models."""
from __future__ import annotations

from typing import Dict, List, Sequence

from ..config import ModelSpec
from .base import Backend, Completion, GenParams


class HFBackend(Backend):
    def __init__(self, spec: ModelSpec, seed: int = 0, device: str = "cpu"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.spec = spec
        self.think_close = spec.think_close
        self.torch = torch
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(spec.repo, revision=spec.revision)
        self.model = AutoModelForCausalLM.from_pretrained(spec.repo, revision=spec.revision,
                                                          torch_dtype=torch.float32).to(device).eval()
        self.seed = seed

    def chat_prompt(self, message: str, thinking: bool) -> str:
        msgs = [{"role": "user", "content": message}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                            **{self.spec.thinking_switch: thinking})

    def single_token_id(self, text: str) -> int:
        ids = self.tok.encode(text, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"{text!r} is {len(ids)} tokens")
        return ids[0]

    def count_tokens(self, text: str) -> int:
        return len(self.tok.encode(text, add_special_tokens=False))

    def generate(self, prompts: Sequence[str], params: Sequence[GenParams]) -> List[Completion]:
        torch = self.torch
        out: List[Completion] = []
        for prompt, p in zip(prompts, params):
            if p.seed is not None:
                torch.manual_seed(p.seed)
            enc = self.tok(prompt, return_tensors="pt", add_special_tokens=False).to(self.device)
            kw = dict(max_new_tokens=p.max_tokens, return_dict_in_generate=True, output_scores=True,
                      pad_token_id=self.tok.eos_token_id)
            if p.temperature > 0:
                kw.update(do_sample=True, temperature=p.temperature, top_p=p.top_p)
                if p.top_k and p.top_k > 0:
                    kw["top_k"] = p.top_k
            else:
                kw["do_sample"] = False
            if p.stop:
                kw.update(stop_strings=list(p.stop), tokenizer=self.tok)
            with torch.no_grad():
                gen = self.model.generate(**enc, **kw)
            new = gen.sequences[0, enc["input_ids"].shape[1]:]
            text = self.tok.decode(new, skip_special_tokens=False)
            eos = self.tok.eos_token or ""
            hit_stop = any(s in text for s in p.stop) or (eos and text.endswith(eos))
            if eos and text.endswith(eos):
                text = text[: -len(eos)]
            finish = "stop" if hit_stop or len(new) < p.max_tokens else "length"
            mean_lp = None
            if p.logprobs and len(new):
                scores = self.model.compute_transition_scores(gen.sequences, gen.scores, normalize_logits=True)
                mean_lp = float(scores[0].mean())
            out.append(Completion(text=text, n_tokens=int(len(new)), finish_reason=finish, mean_logprob=mean_lp))
        return out

    def next_token_logprobs(self, prompts: Sequence[str], candidates: Sequence[int]) -> List[Dict[int, float]]:
        torch = self.torch
        res = []
        for prompt in prompts:
            enc = self.tok(prompt, return_tensors="pt", add_special_tokens=False).to(self.device)
            with torch.no_grad():
                logits = self.model(**enc).logits[0, -1]
            lp = torch.log_softmax(logits.float(), dim=-1)
            res.append({c: float(lp[c]) for c in candidates})
        return res
