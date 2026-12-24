"""Granite (3.x): Llama with four constants, on the embedding, the attention scores, the residual branches and the logits."""
from __future__ import annotations

from .base import Arch

# "\n". The tokenizer adds no first token, and <|endoftext|>, the config's bos_token_id, makes the model itself much worse
# (loss 4.7 on public text, against 2.1 with none and 2.1 with this one) and its norms' inputs 200 times wider
FIRST_TOKEN = 203
SETTINGS = {"embedding_multiplier", "attention_multiplier", "residual_multiplier", "logits_scaling"}


def arch(config: dict, head_dim: int) -> Arch:
    return Arch("granite", head_dim, tied=bool(config.get("tie_word_embeddings", False)),
                embed_scale=float(config.get("embedding_multiplier", 1.0)),
                query_scale=float(config.get("attention_multiplier", 1.0)),
                residual_scale=float(config.get("residual_multiplier", 1.0)),
                logit_scale=1.0 / float(config.get("logits_scaling", 1.0)),
                hf_module="transformers.models.granite.modeling_granite")
