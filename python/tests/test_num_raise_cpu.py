"""SM_NUM_RAISE: the softmax numerator refreshes landed lower (impl/attention/raises.py) and its probe-to-switch
step (scripts/utils/delib_drops.py)."""
import json
import os
import sys
import types

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "scripts", "utils"))


def test_the_switch_names_block_and_refresh(monkeypatch):
    from perseus.impl import attention as A
    seen = []
    fhe = types.SimpleNamespace(steps=["blk6", "softmax"], raise_drop=0)
    ops = types.SimpleNamespace(fhe=fhe, bootstrap_real=lambda x: seen.append(fhe.raise_drop) or x)
    monkeypatch.setenv("SM_NUM_RAISE", "6:0:4,31:1:5")
    A._num_refresh(ops, 0, 0)
    A._num_refresh(ops, 0, 1)
    fhe.steps = ["blk31", "softmax"]
    A._num_refresh(ops, 0, 1)
    monkeypatch.delenv("SM_NUM_RAISE")
    A._num_refresh(ops, 0, 1)
    assert seen == [4, 0, 5, 0] and fhe.raise_drop == 0


def test_the_probe_becomes_the_switch(tmp_path, capsys, monkeypatch):
    import delib_drops
    monkeypatch.delenv("SM_NUM_RAISE", raising=False)
    monkeypatch.delenv("KV_PUSH_RAISE", raising=False)
    node = lambda step, out: {"op_type": "deliberate_bootstrap", "step": step, "output": out,
                              "args": {"route": {"slots": 0, "real": True}}}
    d = tmp_path / "g" / "block_3"
    d.mkdir(parents=True)
    (d / "graph.json").write_text(json.dumps({"nodes": [
        node("blk3.kv_push", "k"), node("blk3.softmax", "a"), node("blk3.softmax", "b")]}))
    log = tmp_path / "log"
    log.write_text("[plan] [block_3] (entry)\n[plan] delib drop probe: 2 of 3 deliberate refreshes could drop "
                   "({4: 1, 2: 1}): k:2 b:4\n")
    delib_drops.main(str(log), str(tmp_path / "g"))
    assert capsys.readouterr().out.split() == ["KV_PUSH_RAISE=3:2", "SM_NUM_RAISE=3:1:4"]
