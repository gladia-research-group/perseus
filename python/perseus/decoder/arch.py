"""The architecture of the decoder a checkpoint names: its family's description (perseus.models, one file per family), its
slot geometry, and where its calibrated configs and plans live.

The decoder is RMSNorm -> GQA attention with RoPE -> residual -> RMSNorm -> gated MLP -> residual, a final RMSNorm and an LM
head, on the cachemir decode path. An `Arch` names everything a family changes in that shape, and every module here reads it."""
from __future__ import annotations

import os

from perseus.settings import switch
from perseus import models
from perseus.models.base import Arch, Model


# Arch.act -> the names a config gives it
ACTS = {"silu": ("silu", "swish"), "gelu_tanh": ("gelu_pytorch_tanh",)}
# family -> the config settings of its own that arch_of reads (`perseus verify` reports any other)
SETTINGS = {f: getattr(models.family(f), "SETTINGS", set()) for f in models.FAMILIES}


def block_tensors(ar: Arch) -> set[str]:
    """The tensors of one block the port reads."""
    norms = ("input_layernorm", ar.pre_mlp_norm) + (ar.post_norms or ())
    out = {f"self_attn.{p}_proj.weight" for p in ("q", "k", "v", "o")} | {f"mlp.{p}_proj.weight" for p in ("gate", "up", "down")}
    out |= {f"self_attn.{p}_proj.bias" for p in "qkv"} if ar.qkv_bias else set()
    return out | {f"{n}.weight" for n in norms}


def arch_of(config: dict) -> Arch:
    """The Arch of an HF config (its model_type's file in perseus.models)."""
    mt = config.get("model_type")
    f = models.family(mt)
    if f is None:
        raise ValueError(f"no decoder Arch for model_type {mt!r} ({', '.join(models.FAMILIES)}): add python/perseus/models/{mt}.py")
    return f.arch(config, int(config.get("head_dim") or int(config["hidden_size"]) // int(config["num_attention_heads"])))


# alias -> Model; --model / $PERSEUS_DECODER take an alias or an HF name (an unlisted one runs with --configs given)
MODELS = models.checkpoints()


def resolve_model(name: str | None = None) -> str:
    """The HF name of an alias or name (default $PERSEUS_DECODER, else $LLAMA_MODEL, else Llama-3.1-8B)."""
    name = name or switch("PERSEUS_DECODER") or switch("LLAMA_MODEL") or "llama31_8b"
    return MODELS[name].name if name in MODELS else name


def slug(name: str) -> str:
    """The file name of an HF name: its configs and plans carry it (Qwen/Qwen2.5-0.5B: qwen2_5_0_5b)."""
    import re
    return re.sub(r"[^a-z0-9]+", "_", name.rstrip("/").split("/")[-1].lower()).strip("_")


def port_entry(name: str) -> Model:
    """Where the port of any checkpoint lives: its MODELS entry, else the paths its name gives."""
    hf = resolve_model(name)
    listed = next((m for m in MODELS.values() if m.name == hf), None)
    s = slug(hf)
    return listed or Model(hf, f"configs/model/approximation/{s}_n32_ctx512/configs.json", f"{s}_decode", f"{s}_prefill")


def model_entry(name: str) -> Model | None:
    """The entry of an HF name or alias, or None when it has not been ported (no calibrated configs)."""
    from perseus._paths import resolve
    m = port_entry(name)
    return m if m in MODELS.values() or os.path.exists(resolve(m.configs)) else None


def model_dims(config: dict, N: int = 32768):
    """The slot geometry: the hidden and MLP widths padded to powers of two, hid / head_dim head slots of which the model's
    heads are the first (Llama: as many slots as heads; Gemma-2: 16 slots of 256, 8 live)."""
    from perseus.impl.layout import Dims
    d, E, H = int(config["hidden_size"]), int(config["intermediate_size"]), int(config["num_attention_heads"])
    dh = arch_of(config).head_dim
    hid, Ep = 1 << (d - 1).bit_length(), 1 << (E - 1).bit_length()
    if hid % dh or H * dh > hid:
        raise ValueError(f"{H} heads of {dh} do not fit a {hid}-wide hidden")
    if H * dh == d and hid // dh == H:
        return Dims(N, hid, d, H, H, Ep, E)
    return Dims(N, hid, d, hid // dh, H, Ep, E, head_real=dh)


def softcap(x, cap):
    """cap tanh(x / cap) (numpy), or x when cap is None."""
    import numpy as np
    x = np.asarray(x, dtype=np.float64)
    return x if not cap else cap * np.tanh(x / cap)
