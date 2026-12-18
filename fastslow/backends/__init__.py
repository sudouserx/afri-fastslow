"""Model backends. ``load_backend`` picks the implementation named in the model spec."""
from __future__ import annotations

from typing import Optional

from ..config import ModelSpec
from .base import Backend, Completion, GenParams


def load_backend(spec: ModelSpec, seed: int = 0, override: Optional[str] = None) -> Backend:
    kind = override or spec.backend
    if kind == "vllm":
        from .vllm_backend import VLLMBackend

        return VLLMBackend(spec, seed)
    if kind == "hf":
        from .hf_backend import HFBackend

        return HFBackend(spec, seed)
    if kind == "mock":
        from .mock_backend import MockBackend

        return MockBackend(spec.id, seed)
    raise ValueError(f"Unknown backend {kind!r}")


__all__ = ["Backend", "Completion", "GenParams", "load_backend"]
