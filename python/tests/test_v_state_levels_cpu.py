"""The V cache states' levels over plan windows (impl.driver.v_state_levels): a state pushed under one window is read
under every later one, so it is kept at the richest level any of them reads."""
import json

from perseus.impl.driver import v_state_levels


def _plan(d, levels):
    d.mkdir()
    for b, lv in enumerate(levels):
        name = f"sc_blk{b}_softmaxv_5"
        summary = {"final_named_levels": {name: lv}, "final_named_degs": {name: 2 if lv else 1}}
        (d / f"block_{b}_placement.json").write_text(json.dumps({"summary": summary}))
    return str(d)


def test_one_plan_keeps_its_own_levels(tmp_path):
    w = _plan(tmp_path / "w16", [34, 32])
    assert v_state_levels(w, 2) == [32, 30]


def test_the_richest_level_of_the_later_windows(tmp_path):
    w16 = _plan(tmp_path / "w16", [34, 32])
    w128 = _plan(tmp_path / "w128", [32, 32])
    assert v_state_levels((w16, w128), 2) == [30, 30]
    assert v_state_levels((w128,), 2) == [30, 30]


def test_a_window_without_the_product_keeps_the_refresh_level(tmp_path):
    w16 = _plan(tmp_path / "w16", [34, 32])
    w128 = _plan(tmp_path / "w128", [0, 32])
    assert v_state_levels((w16, w128), 2) == [0, 30]


def test_off(tmp_path, monkeypatch):
    monkeypatch.setenv("KV_V_LEVEL", "0")
    w = _plan(tmp_path / "w16_off", [34, 32])
    assert v_state_levels(w, 2) == [0, 0]
