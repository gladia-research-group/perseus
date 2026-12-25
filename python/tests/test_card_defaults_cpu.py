"""examples.defaults.apply_card: stored keys (and what goes with them) on a B200, nothing new on an RTX PRO 6000, and an
explicit --key-layout or an environment switch always first."""
import argparse
import os
import subprocess
from unittest import mock

import pytest

from perseus.examples import defaults
from perseus.examples.defaults import CARD_ENV, CARD_MODEL_ENV, KERNEL_MODEL_ENV, apply_card

B200, RTX = ("10.0", 179.1), ("12.0", 95.6)
HELD = CARD_MODEL_ENV["llama_decode"]
_KERNELS, _KERNELS_STORED = ({**k, **KERNEL_MODEL_ENV["llama_decode"]} for k in (defaults._KERNELS, defaults._KERNELS_STORED))


def _run(card, model="llama_decode", env=None, **args):
    """(key layout, the switches set) of a run on `card`."""
    a = argparse.Namespace(**{"device": 0, "key_layout": None, **args})
    env = env or {}
    with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(defaults, "card", lambda _d=None: card):
        apply_card(model, a)
        return a.key_layout, {k: v for k, v in os.environ.items() if k not in env or env[k] != v}


def _on_two(model, env):
    """`env` for a model that takes the kernels on two GPUs, nothing for the others."""
    return env if model in defaults.TWO_GPU_KERNEL_MODELS else {}


@pytest.mark.parametrize("model,args", [("vit", {}), ("whisper_encoder", {}), ("gpt2_prefill", {"tokens": 128}), ("bert", {})])
def test_the_other_prefills_take_both_kernel_sets_on_one_gpu(model, args):
    assert _run(RTX, model, **args) == ("packed", {**defaults._KERNELS, **defaults._KERNELS_PREFILL})
    two = {k: v for k, v in {**defaults._KERNELS, **defaults._KERNELS_PREFILL}.items() if k not in defaults.ONE_GPU_ONLY}
    assert _run(RTX, model, env={"PC_REMOTE_DEVICE": "1"}, **args) == ("packed", _on_two(model, two))
    assert _run(RTX, model, env={"PC_REMOTE_DEVICE": "1,2"}, **args) == ("packed", {})


def test_the_two_kernel_sets_agree():
    both = defaults._KERNELS.keys() & defaults._KERNELS_PREFILL.keys()
    assert both and all(defaults._KERNELS[k] == defaults._KERNELS_PREFILL[k] for k in both)


def test_no_card_takes_the_long_run_key_dots():
    # PC_TUNE_DOT_RUN gives wrong words beside another stream's kernels (24 Dec 2026: ViT and Whisper runs broke down now and then)
    assert not any("PC_TUNE_DOT_RUN" in k for k in (CARD_ENV, defaults._KERNELS, defaults._KERNELS_STORED, defaults._KERNELS_PREFILL))


@pytest.mark.parametrize("model", ["sana", "gpt2_decode", "whisper_decode"])
def test_the_kernels_on_one_gpu(model):
    assert _run(RTX, model, key_layout="packed") == ("packed", defaults._KERNELS)


@pytest.mark.parametrize("model", ["llama_prefill", "gemma2_decode"])
def test_rtx_pro_6000_keeps_its_defaults(model):
    assert _run(RTX, model) == ("packed", {})
    assert _run(RTX, model, key_layout="dense") == ("dense", {})


def test_b200_reads_stored_keys():
    assert _run(B200) == ("dense", {**CARD_ENV, **HELD, **_KERNELS_STORED})
    assert _run(B200, key_layout="dense") == ("dense", {**CARD_ENV, **HELD, **_KERNELS_STORED})


@pytest.mark.parametrize("model", ["llama_prefill", "gpt2_prefill", "bert", "vit", "whisper_encoder"])
def test_b200_prefills_take_the_stored_and_the_prefill_kernels(model):
    want = {**CARD_ENV, **defaults._KERNELS_STORED, **defaults._KERNELS_PREFILL}
    assert _run(B200, model, tokens=128) == ("dense", want)
    assert all(defaults._KERNELS_STORED.get(k, v) == v for k, v in defaults._KERNELS_PREFILL.items())
    two = {k: v for k, v in {**defaults._KERNELS, **defaults._KERNELS_PREFILL}.items() if k not in defaults.ONE_GPU_ONLY}
    if model != "llama_prefill":
        assert _run(B200, model, tokens=128, env={"PC_REMOTE_DEVICE": "1"}) == ("packed", _on_two(model, two))


@pytest.mark.parametrize("model", ["resnet", "resnet_batch", "resnet18"])
def test_b200_resnets_read_stored_keys(model):
    assert _run(B200, model) == ("dense", {**CARD_ENV, **defaults._KERNELS_STORED})


def test_explicit_settings_win():
    assert _run(B200, key_layout="packed") == ("packed", _KERNELS)
    layout, got = _run(B200, env={"PC_KEYS_CACHED": "lt", "PC_STREAM_HELD": "0"})
    assert layout == "dense" and "PC_KEYS_CACHED" not in got and "PC_STREAM_HELD" not in got and got["PC_KV_DEVICE"] == "1"


def test_packed_without_the_memory_a_gpu_or_an_answer():
    assert _run(("10.0", 90.0)) == ("packed", _KERNELS)      # a slice of the card
    assert _run(None) == ("packed", _KERNELS)                # nvidia-smi absent or silent
    assert _run(B200, env={"PC_REMOTE_DEVICE": "1"}) == ("packed", {k: v for k, v in _KERNELS.items() if k not in defaults.ONE_GPU_ONLY})
    assert _run(B200, env={"PC_REMOTE_DEVICE": "1,2"}) == ("packed", {})
    for flag in ("fake", "capture", "cpu"):
        assert _run(B200, **{flag: True}) == ("packed", {})
    assert _run(B200, compile_only=True) == ("packed", _KERNELS)


def test_llama_decode_takes_the_kernels_of_its_card():
    assert _run(RTX) == ("packed", _KERNELS) and _run(RTX, key_layout="dense") == ("dense", _KERNELS)
    assert "PC_COEFF_MANY" not in _run(RTX, env={"PC_COEFF_MANY": "0"})[1]
    for card, model, env, want in ((RTX, "llama_decode", {}, 16), (RTX, "gemma2_decode", {}, 8), (RTX, "llama_decode", {"PC_REMOTE_DEVICE": "1"}, 8)):
        a = argparse.Namespace(device=0, key_layout=None, stc_cache=None)
        with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(defaults, "card", lambda _d=None: card):
            apply_card(model, a)
        assert a.stc_cache == want


@pytest.mark.parametrize("out,want", [("10.0, 183359\n", ("10.0", 183359 / 1024)), ("12.0, 97887\n", ("12.0", 97887 / 1024)),
                                      ("", None), ("Failed to initialize NVML: Unknown Error\n", None), ("[N/A], [N/A]\n", None)])
def test_card_query(out, want):
    done = subprocess.CompletedProcess([], 0, stdout=out, stderr="")
    with mock.patch.dict(os.environ, {}, clear=True), mock.patch.object(subprocess, "run", return_value=done) as run:
        assert defaults.card(0) == want
        assert run.call_args.args[0][-2:] == ["-i", "0"]
    with mock.patch.object(subprocess, "run", side_effect=FileNotFoundError):
        assert defaults.card(0) is None


def test_resnet18_takes_the_kernels_it_was_timed_with():
    layout, got = _run(RTX, "resnet18", env=dict(defaults.RUN_ENV["resnet18"]), key_layout="packed")
    assert layout == "packed" and got == {k: v for k, v in defaults._KERNELS.items() if k not in ("PC_COEFF_MANY", "PC_PATCH_AHEAD")}
    assert _run(RTX, "resnet18", env={"PC_REMOTE_DEVICE": "1"}, key_layout="packed") == ("packed", {})


def test_llama_prefill_takes_the_prefill_kernels():
    want = defaults._KERNELS_PREFILL
    assert "PC_RS_GROUP" not in want
    assert _run(RTX, "llama_prefill", tokens=128) == ("packed", want)
    assert _run(RTX, "llama_prefill", tokens=128, key_layout="packed") == ("packed", want)
    assert _run(RTX, "llama_prefill", tokens=128, compile_only=True) == ("packed", want)


def test_llama_on_two_gpus():
    """The switches of the runs timed on two GPUs (25 Dec 2026): the kernels, under what the GPU count sets."""
    for model, want in (("llama_prefill", {**defaults._KERNELS_PREFILL, "PC_INTERLEAVE": "list:2", "PC_REPLICA_BATCH": "1"}),
                        ("llama_decode", {**{k: v for k, v in _KERNELS.items() if k != "PC_PATCH_AHEAD"}})):
        a = argparse.Namespace(device=0, key_layout=None, tokens=128, stc_cache=None)
        with mock.patch.dict(os.environ, {"PC_REMOTE_DEVICE": "1"}, clear=True):
            defaults.apply_env(model)
            apply_card(model, a)
            assert want.items() <= os.environ.items() and not {"PC_KV_HOMES", "PC_PATCH_AHEAD"} & os.environ.keys()
        assert (a.key_layout, a.stc_cache) == ("packed", 8)


def test_llama_prefill_environment_wins():
    got = _run(RTX, "llama_prefill", tokens=128, env={"PC_DENSE_BATCH": "1", "PC_PULL_KS": "0"})[1]
    assert got == {k: v for k, v in defaults._KERNELS_PREFILL.items() if k not in ("PC_DENSE_BATCH", "PC_PULL_KS")}


@pytest.mark.parametrize("model,env,args", [
    ("llama_prefill", {"PC_REMOTE_DEVICE": "1,2"}, {"tokens": 128}),                            # three GPUs
    ("llama_prefill", {}, {"tokens": 512}), ("llama_prefill", {}, {"tokens": 127}),             # other token counts
    ("llama_prefill", {}, {"tokens": 128, "key_layout": "dense"}),                              # stored keys
    ("llama_prefill", {}, {"tokens": 128, "fake": True}), ("llama_prefill", {}, {"tokens": 128, "cpu": True}),
    ("gemma2_prefill", {}, {"tokens": 128}),
])
def test_other_runs_keep_their_switches(model, env, args):
    assert _run(RTX, model, env=env, **args) == (args.get("key_layout", "packed"), {})


@pytest.mark.parametrize("model,env,args,want", [
    ("llama_prefill", {}, {}, 2),
    ("llama_prefill", {}, {"pcmm_batch": 4}, 4), ("llama_prefill", {}, {"pcmm_batch": 0}, 0),   # the command line
    ("llama_prefill", {"PF_PCMM_BATCH": "3"}, {}, None),                                        # the shell's or the plan's
    ("llama_prefill", {"PC_REMOTE_DEVICE": "1"}, {}, 2), ("llama_prefill", {"PC_REMOTE_DEVICE": "1,2"}, {}, None), ("llama_prefill", {}, {"tokens": 512}, None),
    ("gemma2_prefill", {}, {}, None),
])
def test_pcmm_batch(model, env, args, want):
    from perseus.decoder.run_prefill import pcmm_batch
    a = argparse.Namespace(**{"tokens": 128, "key_layout": "packed", "pcmm_batch": None, **args})
    stored = argparse.Namespace(**{**vars(a), "key_layout": "dense", "card_stores": True})      # a B200's stored keys
    dense = argparse.Namespace(**{**vars(a), "key_layout": "dense"})
    with mock.patch.dict(os.environ, env, clear=True):
        assert pcmm_batch(model, a) == want == pcmm_batch(model, stored)
        assert pcmm_batch(model, dense) == (args.get("pcmm_batch"))
