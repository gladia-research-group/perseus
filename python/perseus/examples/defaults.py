"""The plan each example driver runs when `--plan` is not given (device path only; `--fake` / `--capture` stay
plan-free). One entry per (model, token count): a plan is cut for one shape, so a driver asked for another count
still needs an explicit `--plan`. The 512-token decodes run a plan per position window (`WINDOWS`).
"""
from __future__ import annotations

import os

# model -> {T or None (any): plan dir, resolved by perseus._paths.resolve}
PLANS: dict[str, dict[int | None, str]] = {
    # up to 32 cached keys (the server, generation); past them the window plans up to 512 (WINDOWS)
    "gpt2_decode": {None: "bootstrap_placements/gpt2_decode"},
    # past 512 cached keys: one plan for every cache length up to GPT-2's 1,024
    "gpt2_decode_ctx1024": {None: "bootstrap_placements/gpt2_decode_ctx1024"},
    # to the first token: the blocks, the last position's LM head and the encrypted argmax
    "gpt2_prefill": {128: "bootstrap_placements/gpt2_prefill128"},
    "bert": {128: "bootstrap_placements/bert_sst2_128"},
    # StC-first dense refreshes, their inputs capped at its entry level (46)
    "vit": {None: "bootstrap_placements/vit_b16_224"},
    "llama_prefill": {128: "bootstrap_placements/llama31_8b_prefill128"},
    # one stage (run.py --one-stage), the folded ReLU
    "resnet": {None: "bootstrap_placements/resnet20_folded"},
    # CCMM attention (Gemma's 256 heads as two Llama half-heads, 4-way SinC merge, half pack, causal zeroing)
    "gemma2_prefill": {128: "bootstrap_placements/gemma2_2b_prefill128"},
}

# model -> [(bound, plan dir)]: up to a 512-token context, a plan per position window (`--plan-windows`: a window's plan
# serves the positions below its bound): the first 16 positions (the attention's lanes over the keys' window), then
# one per 128 positions, each sized on its window's magnitudes, one runtime for all
WINDOWS: dict[str, list[tuple[int, str]]] = {
    "gpt2_decode": [(b, f"bootstrap_placements/gpt2_decode_ctx512_w{b}") for b in (16, 128, 256, 384, 512)],
    "llama_decode": [(b, f"bootstrap_placements/llama31_8b_decode_ctx512_w{b}") for b in (16, 128, 256, 384, 512)],
    "gemma2_decode": [(b, f"bootstrap_placements/gemma2_2b_decode_ctx512_w{b}") for b in (16, 128, 256, 384, 512)],
}


def default_plan(model: str, tokens: int | None = None) -> str | None:
    """The default plan of `model` at `tokens` (None when the model has no plan for that shape)."""
    table = PLANS.get(model, {})
    return table.get(tokens, table.get(None))


def default_windows(model: str, tokens: int | None = None) -> list[tuple[int, str]] | None:
    """The default window plans of `model` for a `tokens`-token context (None past the last window)."""
    from perseus._paths import resolve
    # a model ported by name (perseus.decoder.arch.port_entry): the window plans on disk
    windows = WINDOWS.get(model) or [(b, d) for b in (16, 128, 256, 384, 512)
                                     if os.path.isdir(resolve(d := f"bootstrap_placements/{model}_ctx512_w{b}"))]
    return windows if windows and (tokens is None or tokens <= windows[-1][0]) else None


# model -> switches every run of the model takes unless the environment sets them (each won a both-order A/B on it)
RUN_ENV: dict[str, dict[str, str]] = {
    # 11-24 (graphs, 2 forwards): the rotation pairs around the SiLU-GLU dropped (-0.19 s on 1 GPU, -0.135 s on 2) and
    # the softmax reciprocal chain's dense refreshes, 4096-periodic, on the 4096-slot route (-0.10 s / -0.12 s, 1.5 GB
    # more device memory)
    "llama_prefill": {"PC_ROT_CANCEL": "1", "PC_SHRINK_SLOTS": "4096", "PC_SHRINK_MATCH": "attn_softmax"},
    # 11-24 (2 GPUs, graphs): the rotation pairs dropped, -0.05 s and 0.8 GB less device memory
    "gemma2_prefill": {"PC_ROT_CANCEL": "1"},
}

_SCHED2 = {"PC_SCHED2": "1", "PC_SCHED2_FIN": "async"}
_PART = {"PC_SCHED2_PART": "1", "PC_SCHED2_PART_ALL": "1"}
# a token's steps placed by search over the GPUs; the weights kept where they are read (as many as fit), the K/V cache
# on the first GPU, the position's plaintexts copied over without a stop, 1 GB of slots so that none is written again
# at once; the K buckets dealt over both GPUs (PC_KV_HOMES), each summing its own q.K^T scores; the weight sums one by
# one (PC_COEFF_GROUP): each GPU has room for half of the rows, which groups of sums do not split evenly
_DECODE2 = {"PC_REPLICA_SEARCH": "1", "PC_STREAM_HELD": "auto", "PC_KV_DEVICE": "1", "PC_PT_MIRROR_ASYNC": "1",
            "PC_ALLOC_SPARE": "1", "PC_KV_HOMES": "0,1", "PC_COEFF_GROUP": "0"}
# model -> switches of a run with helper GPUs (PC_REMOTE_DEVICE set) unless the environment sets them: the two-device
# compile schedule where it beats the replica lane alone
TWO_GPU_ENV: dict[str, dict[str, str]] = {
    "gpt2_prefill": {**_SCHED2, **_PART},
    "vit": {**_SCHED2, **_PART},
    "bert": dict(_SCHED2),
    "gemma2_prefill": {**_SCHED2, "PC_SCHED2_MEM": "1.1"},
    "llama_decode": dict(_DECODE2),
    "gemma2_decode": dict(_DECODE2),
}
# TWO_GPU_ENV's switches only a run with exactly one helper GPU takes (PC_REMOTE_DEVICE one device): PC_KV_HOMES=0,1
# names this GPU and that helper, and the K split was timed on two GPUs only; with more helpers it would leave the
# others out of the split
ONE_HELPER_ONLY = ("PC_KV_HOMES",)


def apply_env(model: str) -> None:
    """Set `model`'s default switches (RUN_ENV, and TWO_GPU_ENV with helper GPUs) that the environment leaves unset;
    call before the runtime starts (the switches are read once)."""
    remote = os.environ.get("PC_REMOTE_DEVICE", "").strip()
    env = dict(RUN_ENV.get(model, {}))
    if remote not in ("", "0"):
        one = len(remote.split(",")) == 1
        env.update({k: v for k, v in TWO_GPU_ENV.get(model, {}).items() if one or k not in ONE_HELPER_ONLY})
    for k, v in env.items():
        os.environ.setdefault(k, v)
