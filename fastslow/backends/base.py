"""Backend interface shared by the vLLM, Transformers and mock implementations."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence


@dataclass
class GenParams:
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = -1
    max_tokens: int = 512
    stop: List[str] = field(default_factory=list)
    seed: Optional[int] = None
    logprobs: bool = False


@dataclass
class Completion:
    text: str
    n_tokens: int
    finish_reason: str  # "stop" (EOS or stop string) or "length"
    mean_logprob: Optional[float] = None


class Backend(ABC):
    """One loaded model. Every call takes a batch of prompts with one parameter set each."""

    think_open: str = "<think>"
    think_close: str = "</think>"

    @abstractmethod
    def chat_prompt(self, message: str, thinking: bool) -> str:
        """Render a single-turn user message with the model's chat template."""

    @abstractmethod
    def generate(self, prompts: Sequence[str], params: Sequence[GenParams]) -> List[Completion]:
        """One completion per prompt. Raw prompts (already templated) are continued verbatim."""

    @abstractmethod
    def next_token_logprobs(self, prompts: Sequence[str], candidates: Sequence[int]) -> List[Dict[int, float]]:
        """Log-probabilities of candidate token ids as the next token (missing ids omitted)."""

    @abstractmethod
    def single_token_id(self, text: str) -> int:
        """Id of a string that the tokenizer encodes as exactly one token."""

    @abstractmethod
    def count_tokens(self, text: str) -> int:
        ...

    def thinking_switch_works(self) -> bool:
        """True if the chat template renders differently with thinking on and off."""
        return self.chat_prompt("1+1?", True) != self.chat_prompt("1+1?", False)

    def close(self) -> None:  # pragma: no cover - backends release GPU memory on exit
        pass
