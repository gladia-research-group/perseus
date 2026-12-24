"""Qwen2 and Qwen2.5: Llama with biases on the query, key and value projections."""
from __future__ import annotations

from .base import Arch


def arch(config: dict, head_dim: int) -> Arch:
    return Arch("qwen2", head_dim, tied=bool(config.get("tie_word_embeddings", False)), qkv_bias=True,
                sliding_window=config.get("sliding_window") if config.get("use_sliding_window") else None,
                hf_module="transformers.models.qwen2.modeling_qwen2")
