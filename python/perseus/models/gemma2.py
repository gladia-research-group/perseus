"""Gemma-2: norms on the outputs too, capped scores and logits, a GELU gate, a scaled embedding."""
from __future__ import annotations

import math

from .base import Arch, Model

SETTINGS = {"query_pre_attn_scalar", "attn_logit_softcapping", "final_logit_softcapping"}


def arch(config: dict, head_dim: int) -> Arch:
    qs = config.get("query_pre_attn_scalar")
    return Arch("gemma2", head_dim, norm_offset=1.0, pre_mlp_norm="pre_feedforward_layernorm",
                post_norms=("post_attention_layernorm", "post_feedforward_layernorm"), act="gelu_tanh",
                attn_softcap=config.get("attn_logit_softcapping"), final_softcap=config.get("final_logit_softcapping"),
                embed_scale=math.sqrt(int(config["hidden_size"])), tied=bool(config.get("tie_word_embeddings", True)),
                query_scale=None if qs is None or int(qs) == head_dim else float(qs) ** -0.5,
                sliding_window=config.get("sliding_window"), hf_module="transformers.models.gemma2.modeling_gemma2")


CHECKPOINTS = {
    "gemma2_2b": Model("google/gemma-2-2b", "configs/model/approximation/gemma2_2b_n32_ctx512/configs.json", "gemma2_decode",
                       "gemma2_prefill"),
}
