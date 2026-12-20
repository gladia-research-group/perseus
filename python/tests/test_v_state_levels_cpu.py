"""The V cache states' levels (impl.driver.v_state_levels): a state sits at the level of the one product that reads it
(attention.pv_product_name), and a state pushed under one plan window is read under every later one, so it is kept at
the richest level any of them reads."""
import json
import os

import pytest

from perseus._paths import resolve
from perseus.impl.attention import pv_product_name
from perseus.impl.driver import v_state_levels


def _plan(d, levels):
    """A plan dir whose block b's P.V product lands at levels[b] with its rescale pending (0: no such product)."""
    d.mkdir()
    for b, lv in enumerate(levels):
        name = pv_product_name(b)
        summary = {"final_named_levels": {name: lv}, "final_named_degs": {name: 2 if lv else 1}}
        (d / f"block_{b}_placement.json").write_text(json.dumps({"summary": summary}))
    return str(d)


@pytest.mark.parametrize("unit", [1, 2])
def test_one_plan_keeps_its_own_levels(tmp_path, unit):
    w = _plan(tmp_path / "w16", [34, 32])
    assert v_state_levels(w, 2, unit) == [34 - unit, 32 - unit]


def test_the_richest_level_of_the_later_windows(tmp_path):
    w16 = _plan(tmp_path / "w16", [34, 32])
    w128 = _plan(tmp_path / "w128", [32, 32])
    assert v_state_levels((w16, w128), 2, 2) == [30, 30]
    assert v_state_levels((w128,), 2, 2) == [30, 30]


def test_a_window_without_the_product_keeps_the_refresh_level(tmp_path):
    w16 = _plan(tmp_path / "w16", [34, 32])
    w128 = _plan(tmp_path / "w128", [0, 32])
    assert v_state_levels((w16, w128), 2, 2) == [0, 30]


def test_no_plan_no_levels(tmp_path):
    assert v_state_levels(str(tmp_path), 3, 2) == [0, 0, 0]


def test_off_follows_the_environment(tmp_path, monkeypatch):
    """KV_V_LEVEL=0 turns it off whenever it is set, also after the plans were read once."""
    w = _plan(tmp_path / "w16", [34, 32])
    monkeypatch.delenv("KV_V_LEVEL", raising=False)
    assert v_state_levels(w, 2, 2) == [32, 30]
    monkeypatch.setenv("KV_V_LEVEL", "0")
    assert v_state_levels(w, 2, 2) == [0, 0]
    monkeypatch.delenv("KV_V_LEVEL")
    assert v_state_levels(w, 2, 2) == [32, 30]


@pytest.mark.parametrize("plan,n,want", [
    ("llama31_8b_decode_ctx512_w512", 32, {b: 32 if b in (1, 2) else 42 for b in range(32)}),
    ("gpt2_decode", 12, {b: 42 for b in range(12)}),
])
def test_shipped_plans(plan, n, want, monkeypatch):
    d = resolve(f"bootstrap_placements/{plan}")
    if not os.path.exists(os.path.join(d, "block_0_placement.json")):
        pytest.skip(f"{plan} is not here")
    monkeypatch.delenv("KV_V_LEVEL", raising=False)
    assert dict(enumerate(v_state_levels(d, n, 2))) == want
