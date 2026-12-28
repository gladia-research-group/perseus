"""The plan each example driver runs when `--plan` is not given (device path only; `--fake` / `--capture` stay
plan-free). One entry per (model, token count): a plan is cut for one shape, so a driver asked for another count
still needs an explicit `--plan`. The 512-token decodes run a plan per position window (`WINDOWS`).
"""
from __future__ import annotations

import os
import subprocess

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
    "vit": {None: "bootstrap_placements/vit_b16_224_n"},
    # wider SiLU and norm ranges than llama31_8b_prefill128, the half-temperature softmax in 19 blocks
    "llama_prefill": {128: "bootstrap_placements/llama31_8b_prefill128_wide_half"},
    # one stage, one refresh a residual block: one image in one ciphertext, and 16 images in one run (run.py --batch 16)
    "resnet": {None: "bootstrap_placements/resnet20"},
    "resnet_batch": {None: "bootstrap_placements/resnet20_batch16"},
    # the composite-sign ReLU, one refresh each (run.py --sign-relu)
    "resnet_sign": {None: "bootstrap_placements/resnet20_folded"},
    "resnet18": {None: "bootstrap_placements/resnet18_imagenet"},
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


# the same for a run on one or two GPUs, where it differs: Llama's one plan for every position (the softmax's scores shifted to
# their row's top, one division), checked on the card at 1-3, 14-17, 126-129, 254-257, 382-385 and 500-503 keys
WINDOWS_FEW_GPUS: dict[str, list[tuple[int, str]]] = {
    "llama_decode": [(512, "bootstrap_placements/llama31_8b_decode_ctx512_w512_kdiag_norm14_argmax")],
}


# the same for a run with helper GPUs, where the one-GPU plan has not been run on two (None: no plan has)
PLANS_TWO_GPU: dict[str, dict[int | None, str | None]] = {
    "resnet": {None: "bootstrap_placements/resnet20_folded"},
    "resnet_batch": {None: None},
    "resnet18": {None: "bootstrap_placements/resnet18_imagenet_2gpu"},
}
# the prefill plan whose caches the window plans' decode takes over (decoder.run_handoff), where it is not the default
PLANS_HANDOFF: dict[str, dict[int | None, str]] = {"llama_prefill": {128: "bootstrap_placements/llama31_8b_prefill128"}}


def on_one_gpu() -> bool:
    """Whether this run has no helper GPU (PC_REMOTE_DEVICE unset, empty or 0)."""
    return os.environ.get("PC_REMOTE_DEVICE", "").strip() in ("", "0")


def on_few_gpus() -> bool:
    """Whether this run has one GPU or two (at most one helper in PC_REMOTE_DEVICE)."""
    return "," not in os.environ.get("PC_REMOTE_DEVICE", "")


def default_plan(model: str, tokens: int | None = None, one_gpu: bool = True) -> str | None:
    """The default plan of `model` at `tokens` (None when the model has no plan for that shape)."""
    table = PLANS.get(model, {}) if one_gpu else PLANS_TWO_GPU.get(model, PLANS.get(model, {}))
    return table.get(tokens, table.get(None))


# A single placement and V-cache layout for the entire standalone Llama decode.
LLAMA_SINGLE_REFRESH = "bootstrap_placements/llama31_8b_decode_ctx512_single_refresh"


def decode_windows(model: str, a) -> list[tuple[int, str]] | None:
    """Choose one complete plan before recording the first token. Handoff uses default_windows directly."""
    if (model == "llama_decode" and on_one_gpu() and a.argmax and a.window_tokens == 512
            and 0 < a.tokens < 512 and a.key_layout == "packed" and a.packing == "cachemir_complex"
            and not (a.legacy_plan or a.cpu or a.fake or a.compile_only or a.capture or a.graphs
                     or a.configs or a.set or a.layers is not None or a.no_coeff_rows)
            and os.environ.get("PERSEUS_DEVICE") != "cpu" and _rtx_pro_6000_server(a.device)):
        return [(512, LLAMA_SINGLE_REFRESH)]
    return default_windows(model, few_gpus=on_few_gpus())


def _rtx_pro_6000_server(device) -> bool:
    # Query the same physical GPU as card(), without initializing a CUDA context.
    from perseus.runner.env import physical_device
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader",
                                 "-i", physical_device(device)], capture_output=True, text=True, timeout=20, check=True)
    except (OSError, subprocess.SubprocessError):
        return False
    return result.stdout.strip() == "NVIDIA RTX PRO 6000 Blackwell Server Edition"


def default_windows(model: str, tokens: int | None = None, few_gpus: bool = False) -> list[tuple[int, str]] | None:
    """The default window plans of `model` for a `tokens`-token context (None past the last window); `few_gpus`: the
    run has one GPU or two."""
    from perseus._paths import resolve
    if few_gpus and model in WINDOWS_FEW_GPUS:
        windows = WINDOWS_FEW_GPUS[model]
        return windows if tokens is None or tokens <= windows[-1][0] else None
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
    # 12-24 (graphs): next to KERNEL_MODELS' kernels, one key switch less in EvalMod (other last bits); the whole program is
    # one graph, so none for its single refreshes
    "resnet": {"PC_EM_MERGE_TAIL": "1", "PC_BTS_GRAPHS": "0"},
    "resnet_batch": {"PC_EM_MERGE_TAIL": "1", "PC_BTS_GRAPHS": "0"},
    # 12-24: KERNEL_MODELS' kernels as timed on it, without these two
    "resnet18": {"PC_COEFF_MANY": "0", "PC_PATCH_AHEAD": "0"},
}

# The kernels and op orders of 24 Dec 2026 for a run on one GPU, by what the card reads fastest; every one but
# PC_RS_GROUP leaves the words of the ciphertexts as they are. Both cards: refreshes and rotations grouped, several
# weight sums a launch (PC_COEFF_MANY=0 turns that off) ...
_GROUPED = {
    "PC_ROTACC_K": "16", "PC_MSUM_GROUP": "4", "PC_EM_GROUP": "3", "PC_GRID_GROUP": "1",
    "PC_BTS_GRAPHS": "1", "PC_DROP_CLONES": "1", "PC_MAC_SINK": "1", "PC_PATCH_AHEAD": "2", "PC_COEFF_MANY": "8",
    "PC_TUNE_COEFF_LZ": "1", "PC_TUNE_COEFF_BULK": "99", "PC_TUNE_BCONV_TC": "2", "PC_TUNE_BCONV_LOOP": "1", "PC_TUNE_SPREAD": "1",
}
# ... with packed keys (timed on the RTX PRO 6000)
_KERNELS = {
    **_GROUPED, "PC_EM_RS_GROUP": "4", "PC_COEFF_MANY_CHUNK": "8", "PC_COEFF_MANY_ROWS": "32", "PC_TUNE_COEFF_INT": "1",
    "PC_TUNE_COEFF_BULK_ROWS": "1", "PC_TUNE_ROWS_OCC": "14", "PC_TUNE_RQ_K": "4", "PC_TUNE_RQ_OCC": "1",
}
# ... with stored keys (timed on the B200): weight rows stay stored too, as many as the free memory takes
# (never PC_TUNE_DOT_RUN: beside another stream's kernels its key dots give wrong words now and then, on both cards)
_KERNELS_STORED = {
    # rescales grouped too: as measured there; it redraws the rounding noise (recorded scales at most 7e-13 apart)
    "PC_RS_GROUP": "4",
    **_GROUPED, "PC_COEFF_MANY_CHUNK": "16", "PC_COEFF_MANY_ROWS": "64", "PC_COEFF_MANY_STORE": "auto",
    "PC_COEFF_MANY_STORE_HALF": "1", "PC_COEFF_MANY_STORE_ELASTIC": "1", "PC_TUNE_COEFF_BULK_ROWS": "2",
    "PC_TUNE_DOT": "11", "PC_TUNE_FP_RED": "1", "PC_TUNE_NTT_FP": "2", "PC_TUNE_NTT_FP_AT": "8",
    "PC_TUNE_STAGE_K": "22", "PC_TUNE_BCONV_QUICK": "2", "PC_KS_EPI": "1", "PC_TUNE_KS_MID": "64", "PC_TUNE_KS_MID_OCC": "6",
    "PC_TUNE_KS_MID_T": "1", "PC_TUNE_KS_MID_T_MIN": "27", "PC_TUNE_LIN_T": "1",
    "PC_TUNE_ROWS_TAB": "f6=q4,f12=s,f28=d,f40=b2,f56=s,f9999=u,o6=s,o12=q4,o28=w,o40=s,o9999=u,i12=u,i28=v,i40=b3,i107=s,i9999=u",
}
# ... for a prefill (PCMM and CCMM products) on one GPU, packed keys or a card's stored ones: refreshes in pairs, the products' transforms and key
# switches on their own kernels, conjugations and lone products grouped, EvalMod transforms put off until the sum they
# enter. The words are those of a run without them (no PC_RS_GROUP: it redraws the rounding noise)
_KERNELS_PREFILL = {
    "PC_STC_BATCH": "4", "PC_DENSE_BATCH": "2", "PC_PULL_DENSE": "one", "PC_DENSE_CF": "1", "PC_CCMM_BATCH": "2",
    "PC_PULL_KS": "1", "PC_ROTACC_K": "16", "PC_GRID_GROUP": "1", "PC_DROP_CLONES": "1",
    "PC_EM_GROUP": "3", "PC_EM_RS_GROUP": "4", "PC_EM_LAZY_NTT": "1",
    "PC_TUNE_PCMM": "1", "PC_TUNE_PCMM_JOINT": "1", "PC_TUNE_PCMM_KS": "4", "PC_TUNE_CCMM": "1",
    "PC_TUNE_RQ_K": "4", "PC_TUNE_RQ_OCC": "1", "PC_TUNE_ROWS_OCC": "14", "PC_TUNE_BCONV_TC": "2", "PC_TUNE_BCONV_LOOP": "1",
    "PC_TUNE_SPREAD": "1",
}
# the models that take _KERNELS_PREFILL -> the token count they were checked at (None: any)
PREFILL_KERNEL_MODELS: dict[str, int | None] = {"llama_prefill": 128, "gpt2_prefill": 128, "bert": None, "vit": None, "whisper_encoder": None}
# the models that take _KERNELS / _KERNELS_STORED (apply_card); one joins once its words are checked on the card
KERNEL_MODELS = ("llama_decode", "gpt2_decode", "whisper_decode", "resnet", "resnet_batch", "resnet18", "whisper_encoder", "vit", "gpt2_prefill", "bert", "sana")
# ... those of KERNEL_MODELS and PREFILL_KERNEL_MODELS that take them with exactly one helper GPU too, packed keys on
# both, each timed on two GPUs; what TWO_GPU_ENV and N_GPU_ENV set there stays (apply_env comes first)
TWO_GPU_KERNEL_MODELS: tuple[str, ...] = ("llama_decode", "llama_prefill", "gpt2_prefill", "bert", "vit", "whisper_encoder")
# ... and the switches of the kernels for one GPU only
ONE_GPU_ONLY = ("PC_PATCH_AHEAD",)
# ... and what a model takes next to them (other last bits, checked with its plan): one key switch less in EvalMod, a
# cheaper EvalMod on the refreshes that need less precision, the root mean square on one lane
KERNEL_MODEL_ENV: dict[str, dict[str, str]] = {
    "llama_decode": {"PC_EM_MERGE_TAIL": "1", "PC_BTS_EM_LOW": "w14@3,4,5", "RMS_LANE0": "1"},
}

_SCHED2 = {"PC_SCHED2": "1", "PC_SCHED2_FIN": "async"}
_PART = {"PC_SCHED2_PART": "1", "PC_SCHED2_PART_ALL": "1"}
# a token's steps placed by search over the GPUs; the weights kept where they are read (as many as fit), the K/V cache
# on the first GPU, the position's plaintexts copied over without a stop, 1 GB of slots so that none is written again
# at once; the K buckets dealt over both GPUs (PC_KV_HOMES), each summing its own q.K^T scores; the weight sums one by
# one (PC_COEFF_MANY, PC_COEFF_GROUP): each GPU has room for half of the rows, which groups of sums do not split evenly
_DECODE2 = {"PC_REPLICA_SEARCH": "1", "PC_STREAM_HELD": "auto", "PC_KV_DEVICE": "1", "PC_PT_MIRROR_ASYNC": "1",
            "PC_ALLOC_SPARE": "1", "PC_KV_HOMES": "0,1", "PC_COEFF_MANY": "0", "PC_COEFF_GROUP": "0"}
# model -> switches of a run with helper GPUs (PC_REMOTE_DEVICE set) unless the environment sets them: the two-device
# compile schedule where it beats the replica lane alone
TWO_GPU_ENV: dict[str, dict[str, str]] = {
    "gpt2_prefill": {**_SCHED2, **_PART, "PC_REPLICA_SEARCH": "1"},
    # 12-25: a cap on the live values (without it the plan needs 6 GB more than the card has), faster than a looser one
    "vit": {**_SCHED2, **_PART, "PC_SCHED2_MEM": "2"},
    "bert": {**_SCHED2, "PC_REPLICA_SEARCH": "1"},
    "gemma2_prefill": {**_SCHED2, "PC_SCHED2_MEM": "1.1"},
    # its plan's diagonal K cache stays whole on the first GPU; on two GPUs its weight sums run several a launch
    # (_KERNELS; 3.20 -> 3.07 s a token)
    "llama_decode": {k: v for k, v in _DECODE2.items() if k not in ("PC_KV_HOMES", "PC_COEFF_MANY", "PC_COEFF_GROUP")},
    "gemma2_decode": dict(_DECODE2),
}
# TWO_GPU_ENV's switches only a run with exactly one helper GPU takes (PC_REMOTE_DEVICE one device): PC_KV_HOMES=0,1
# names this GPU and that helper, and the K split was timed on two GPUs only; with more helpers it would leave the
# others out of the split
ONE_HELPER_ONLY = ("PC_KV_HOMES",)


# the 128-token Llama prefill: refreshes placed like any other step by the search, at a profile of this prefill, over
# steps in the order an ideal schedule on this many GPUs starts them; without the search's restarts (1 % of the block's
# time, ten times the search)
_PREFILL_N = {"PC_REPLICA_SEARCH": "1", "PC_REPLICA_ROUNDS": "0", "PC_REPLICA_COST": "prefill",
              "PC_INTERLEAVE": "list:{n}"}
# model -> GPUs of the run -> switches, as TWO_GPU_ENV but by the count: the entry of the largest count not above the
# run's; {n}: the count. Two GPUs: dense refreshes in pairs, each pair whole on one GPU; more: one at a time.
N_GPU_ENV: dict[str, dict[int, dict[str, str]]] = {
    "llama_prefill": {
        2: {**_PREFILL_N, "PC_DENSE_BATCH": "2", "PC_REPLICA_BATCH": "1", "PC_DENSE_CF": "1"},
        3: {**_PREFILL_N, "PC_DENSE_BATCH": "0"},
    },
    "llama_decode": {3: {"PC_COEFF_MANY": "0", "PC_COEFF_GROUP": "0"}},
}


def apply_env(model: str) -> None:
    """Set `model`'s default switches (RUN_ENV, and TWO_GPU_ENV and N_GPU_ENV with helper GPUs) that the environment leaves unset;
    call before the runtime starts (the switches are read once)."""
    remote = os.environ.get("PC_REMOTE_DEVICE", "").strip()
    env = dict(RUN_ENV.get(model, {}))
    if remote not in ("", "0"):
        n = 1 + len(remote.split(","))
        one = n == 2
        env.update({k: v for k, v in TWO_GPU_ENV.get(model, {}).items() if one or k not in ONE_HELPER_ONLY})
        by_n = N_GPU_ENV.get(model, {})
        env.update({k: v.format(n=n) for k, v in by_n.get(max((c for c in by_n if c <= n), default=0), {}).items()})
    for k, v in env.items():
        os.environ.setdefault(k, v)


# Cards on which reading a stored key half beats regenerating it from its seed: compute capability -> the least device
# memory (GiB) for it. The B200 (sm_100, 148 SMs, HBM) has ~0.6x the integer rate of the RTX PRO 6000 (sm_120) and
# several times its memory bandwidth; every card not listed keeps the packed keys.
DENSE_KEY_CARDS: dict[str, int] = {"10.0": 160}
# a run on such a card, unless the environment sets them: every bootstrap key switch reads the stored half ...
CARD_ENV = {
    "PC_KEYS_CACHED": "ks,lt,relin,spru",
    # the products keep their fused rescale over stored keys, and banded keys read their stored half too
    "PC_EM_FUSE_CACHED": "1", "PC_KEYS_STORED_BANDS": "1",
    # the kernel variants that won on the B200 with the same words (22 Dec 2026): bulk reads in the refresh's transform
    # stages (dense refresh 10.0 -> 7.7 ms), lazy passes in the weight sums (0.67x), several key dots per launch (0.61x)
    "PC_TUNE_STAGE": "11", "PC_TUNE_COEFF_LZ": "1", "PC_TUNE_DENSE_K": "4",
}
# ... and, by model, what else stays on the device (512-token Llama decode: weights and K/V cache next to dense keys)
CARD_MODEL_ENV: dict[str, dict[str, str]] = {
    "llama_decode": {"PC_STREAM_HELD": "auto", "PC_KV_DEVICE": "1", "PC_ALLOC_SPARE": "1"},
}


def card(device=None) -> tuple[str, float] | None:
    """(compute capability, memory in GiB) of the GPU a run uses, None when nvidia-smi does not tell. Asked outside
    the process: a CUDA call here would fix the visible devices before `env.export_env` sets them."""
    from perseus.runner.env import physical_device
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap,memory.total", "--format=csv,noheader,nounits",
                              "-i", physical_device(device)], capture_output=True, text=True, timeout=20)
        cap, mib = out.stdout.strip().splitlines()[0].split(",")
        return cap.strip(), float(mib) / 1024
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def _takes_kernels(model: str) -> bool:
    """Whether a run of `model` on this many GPUs takes the new kernels: one GPU, or two for TWO_GPU_KERNEL_MODELS."""
    return on_one_gpu() or (on_few_gpus() and model in TWO_GPU_KERNEL_MODELS)


def prefill_kernels(model: str, a) -> bool:
    """Whether a run takes _KERNELS_PREFILL: a model of PREFILL_KERNEL_MODELS at its token count, on one GPU (two:
    TWO_GPU_KERNEL_MODELS), with packed keys or the stored keys of a DENSE_KEY_CARDS card (`a.card_stores`, set by apply_card)."""
    if model not in PREFILL_KERNEL_MODELS or any(getattr(a, k, None) for k in ("fake", "capture", "cpu")):
        return False
    return _takes_kernels(model) and (a.key_layout == "packed" or getattr(a, "card_stores", False)) and PREFILL_KERNEL_MODELS[model] in (None, getattr(a, "tokens", None))


def apply_card(model: str, a) -> None:
    """Resolve what the command line leaves open (None) for the card of the run: `a.key_layout` and, where the
    runner has it, `a.stc_cache`; then set the switches that go with stored keys there and `model`'s kernels
    (KERNEL_MODELS, PREFILL_KERNEL_MODELS). The command line and the environment win. Call before the runtime starts."""
    plain = any(getattr(a, k, None) for k in ("fake", "capture", "cpu"))
    one = os.environ.get("PC_REMOTE_DEVICE", "").strip() in ("", "0")
    c = card(a.device) if one and not plain and not getattr(a, "compile_only", None) and a.key_layout != "packed" else None
    stored = c is not None and c[1] >= DENSE_KEY_CARDS.get(c[0], float("inf"))
    a.card_stores = stored
    kernels = not plain and model in KERNEL_MODELS and _takes_kernels(model)
    if a.key_layout is None:
        a.key_layout = "dense" if stored else "packed"
    if getattr(a, "stc_cache", 0) is None:
        a.stc_cache = 16 if kernels and one else 8
    env = {**CARD_ENV, **CARD_MODEL_ENV.get(model, {})} if stored else {}
    if kernels:
        env.update({**(_KERNELS_STORED if stored else _KERNELS), **KERNEL_MODEL_ENV.get(model, {})})
    if prefill_kernels(model, a):
        env.update({**(_KERNELS_STORED if stored else {}), **_KERNELS_PREFILL})
    if not one:
        env = {k: v for k, v in env.items() if k not in ONE_GPU_ONLY}
    for k, v in env.items():
        os.environ.setdefault(k, v)
