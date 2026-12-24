"""Llama (3, 3.1; SmolLM2): the plain decoder, RMSNorm, grouped-query attention, SiLU-gated MLP."""
from __future__ import annotations

from .base import Arch, Model


def arch(config: dict, head_dim: int) -> Arch:
    return Arch("llama", head_dim, tied=bool(config.get("tie_word_embeddings", False)))


CHECKPOINTS = {
    "llama31_8b": Model("meta-llama/Llama-3.1-8B", "configs/model/approximation/llama31_8b_n32/configs.json",
                        "llama_decode", "llama_prefill"),
}
