"""Machine translation with NLLB-200 (forward into English, and back into the source)."""
from __future__ import annotations

import re
from typing import List, Optional, Sequence, Tuple

from .conditions import _rng


class NLLBTranslator:
    def __init__(self, model_name: str, device: Optional[str] = None, dtype: str = "bfloat16", beams: int = 4,
                 max_new_tokens: int = 512, batch_size: int = 16, revision: Optional[str] = None):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.torch = torch
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if device == "cpu":
            dtype = "float32"
        self.tok = AutoTokenizer.from_pretrained(model_name, revision=revision)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name, revision=revision, torch_dtype=getattr(torch, dtype)).to(device).eval()
        self.device, self.beams, self.max_new, self.bs = device, beams, max_new_tokens, batch_size

    def translate(self, texts: Sequence[str], src: str, tgt: str) -> List[Tuple[str, int]]:
        torch = self.torch
        self.tok.src_lang = src
        bos = self.tok.convert_tokens_to_ids(tgt)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out: List[Optional[Tuple[str, int]]] = [None] * len(texts)
        for s in range(0, len(order), self.bs):
            idx = order[s : s + self.bs]
            enc = self.tok([texts[i] for i in idx], return_tensors="pt", padding=True, truncation=True,
                           max_length=1024).to(self.device)
            with torch.no_grad():
                gen = self.model.generate(**enc, forced_bos_token_id=bos, num_beams=self.beams,
                                          max_new_tokens=self.max_new)
            for i, seq in zip(idx, gen):
                text = self.tok.decode(seq, skip_special_tokens=True)
                n = int((seq != self.tok.pad_token_id).sum()) - 2
                out[i] = (text, max(n, 0))
        return out  # type: ignore[return-value]


class MockTranslator:
    """Stand-in for tests: returns the English reference with some words dropped."""

    def __init__(self, english: dict, seed: int = 0):
        self.english, self.seed = english, seed

    def translate_items(self, items: List[dict], direction: str) -> List[Tuple[str, int]]:
        out = []
        for it in items:
            rng = _rng(self.seed, "mock-mt", it["lang"], it["id"], direction)
            src = self.english[it["id"]]["question"] if direction == "forward" else it["question"]
            words = [w for w in re.sub(r"\[[a-z]{2,3}\]", "", src).split() if rng.random() < 0.8 or w[0].isdigit()]
            prefix = "[en] " if direction == "forward" else f"[{it['lang']}] "
            text = prefix + " ".join(words)
            out.append((text, len(words)))
        return out
