"""The switches examples.defaults.apply_env gives each model on one GPU, with one helper GPU and with two: the decodes'
K split (PC_KV_HOMES) only with exactly one helper."""
import os
from unittest import mock

import pytest

from perseus.examples.defaults import apply_env

SCHED2 = {"PC_SCHED2": "1", "PC_SCHED2_FIN": "async"}
PART = {"PC_SCHED2_PART": "1", "PC_SCHED2_PART_ALL": "1"}
DECODE2 = {"PC_REPLICA_SEARCH": "1", "PC_STREAM_HELD": "auto", "PC_KV_DEVICE": "1", "PC_PT_MIRROR_ASYNC": "1",
           "PC_ALLOC_SPARE": "1", "PC_COEFF_MANY": "0", "PC_COEFF_GROUP": "0"}
LLAMA_PF = {"PC_ROT_CANCEL": "1", "PC_SHRINK_SLOTS": "4096", "PC_SHRINK_MATCH": "attn_softmax"}
RESNET = {"PC_EM_MERGE_TAIL": "1", "PC_BTS_GRAPHS": "0"}
LLAMA_PF_N = {**LLAMA_PF, "PC_REPLICA_SEARCH": "1", "PC_REPLICA_ROUNDS": "0", "PC_REPLICA_COST": "prefill"}
# model -> (one GPU, one helper, two helpers)
WANT = {
    "llama_decode": ({}, {k: v for k, v in DECODE2.items() if "COEFF" not in k}, DECODE2),
    "gemma2_decode": ({}, {**DECODE2, "PC_KV_HOMES": "0,1"}, DECODE2),
    "gpt2_decode": ({}, {}, {}),
    "llama_prefill": (LLAMA_PF, {**LLAMA_PF_N, "PC_INTERLEAVE": "list:2", "PC_DENSE_BATCH": "2", "PC_REPLICA_BATCH": "1",
                                 "PC_DENSE_CF": "1"}, {**LLAMA_PF_N, "PC_INTERLEAVE": "list:3", "PC_DENSE_BATCH": "0"}),
    "gemma2_prefill": ({"PC_ROT_CANCEL": "1"},) + ({"PC_ROT_CANCEL": "1", **SCHED2, "PC_SCHED2_MEM": "1.1"},) * 2,
    "gpt2_prefill": ({},) + ({**SCHED2, **PART, "PC_REPLICA_SEARCH": "1"},) * 2,
    "vit": ({},) + ({**SCHED2, **PART, "PC_SCHED2_MEM": "2"},) * 2,
    "bert": ({},) + ({**SCHED2, "PC_REPLICA_SEARCH": "1"},) * 2,
    "resnet": (RESNET,) * 3,
    "resnet_batch": (RESNET,) * 3,
    "resnet_sign": ({}, {}, {}),
}


def _applied(model, remote):
    """The switches apply_env sets for `model` in an empty environment with PC_REMOTE_DEVICE=`remote` (None: unset)."""
    with mock.patch.dict(os.environ, {} if remote is None else {"PC_REMOTE_DEVICE": remote}, clear=True):
        apply_env(model)
        return {k: v for k, v in os.environ.items() if k != "PC_REMOTE_DEVICE"}


@pytest.mark.parametrize("model", sorted(WANT))
def test_switches_by_gpu_count(model):
    one, helper, helpers = WANT[model]
    assert _applied(model, None) == one
    assert _applied(model, "0") == one
    assert _applied(model, "1") == helper
    assert _applied(model, "1,2") == helpers
    four = {k: v.replace("list:3", "list:4") for k, v in helpers.items()}
    assert _applied(model, "1,2,3") == four


def test_the_environment_wins():
    with mock.patch.dict(os.environ, {"PC_REMOTE_DEVICE": "1", "PC_KV_HOMES": "0"}, clear=True):
        apply_env("llama_decode")
        assert os.environ["PC_KV_HOMES"] == "0" and os.environ["PC_REPLICA_SEARCH"] == "1"
