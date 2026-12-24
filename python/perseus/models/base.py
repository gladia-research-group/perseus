"""What a decoder family is to Perseus (`Arch`) and a shipped checkpoint of it (`Model`). Fields of `Arch`:

- `head_dim`: the attention head width (Llama: hidden / heads; Gemma-2: 256 explicitly). Heads sit in hidden / head_dim
  slots of the padded hidden (`model_dims`), the slots past the model's heads zero.
- `norm_offset`: RMSNorm's gamma is offset + weight (Gemma: 1).
- `pre_mlp_norm`: the MLP's input norm module (Llama: post_attention_layernorm; Gemma-2: pre_feedforward_layernorm).
- `post_norms`: norms on the attention's and the MLP's outputs before their residual add (Gemma-2), or None.
- `act`: the MLP gate's activation, `silu` or `gelu_tanh`.
- `attn_softcap` / `final_softcap`: cap tanh(x / cap) on the attention scores / the logits, or None.
- `embed_scale`: the embedding's scale (Gemma: sqrt(hidden)); `tied`: the LM head is the embedding matrix.
- `query_scale`: the scores' 1/sqrt(.) (Gemma-2: query_pre_attn_scalar); the runtime applies 1/sqrt(head_dim), the
  builder folds the ratio into Q.
- `residual_scale`: the attention's and the MLP's outputs times this before their residual add (Granite; without
  post_norms), folded into their last matrices.
- `logit_scale`: the logits' scale (Granite: 1 / logits_scaling), folded into the LM head.
- `qkv_bias`: the query, key and value projections have biases (Qwen2): the K / V push adds them (weights.push_bias).
- `sliding_window`: the local layers' attention window (Gemma-2); the port runs contexts within it (global attention).
"""
from __future__ import annotations

import dataclasses
import math


@dataclasses.dataclass(frozen=True)
class Arch:
    family: str
    head_dim: int
    norm_offset: float = 0.0
    pre_mlp_norm: str = "post_attention_layernorm"
    post_norms: tuple[str, str] | None = None
    act: str = "silu"
    attn_softcap: float | None = None
    final_softcap: float | None = None
    embed_scale: float = 1.0
    tied: bool = False
    query_scale: float | None = None
    residual_scale: float = 1.0
    logit_scale: float = 1.0
    sliding_window: int | None = None
    qkv_bias: bool = False
    hf_module: str = "transformers.models.llama.modeling_llama"

    @property
    def q_fold(self) -> float:
        """What the builder multiplies Q by: query_scale over the runtime's 1/sqrt(head_dim) (1 when they agree)."""
        return 1.0 if self.query_scale is None else self.query_scale * math.sqrt(self.head_dim)

    @property
    def norm_sites(self) -> tuple[str, ...]:
        """A layer's RMSNorm sites (configs.json `norm` keys layers.<b>.<site>): ln1 the attention's input, ln2 the
        MLP's, ln1p / ln2p their outputs' post norms."""
        return ("ln1", "ln2") + (("ln1p", "ln2p") if self.post_norms else ())

    def norm_module(self, site: str) -> str:
        """The HF module name of a layer's norm site."""
        names = {"ln1": "input_layernorm", "ln2": self.pre_mlp_norm}
        if self.post_norms:
            names.update(ln1p=self.post_norms[0], ln2p=self.post_norms[1])
        return names[site]

    @property
    def act_step(self) -> str:
        """The MLP activation's step name (plans key their recipes on step names)."""
        return {"silu": "silu", "gelu_tanh": "gelu"}[self.act]


@dataclasses.dataclass(frozen=True)
class Model:
    """A shipped checkpoint: its HF name, calibrated approximation configs and defaults.py plan keys (the decode's
    window plans, the prefill's plans by token count)."""
    name: str
    configs: str
    windows: str
    prefill: str
