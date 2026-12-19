"""PLAN_EXIT_RAISE=1 (planner._ExitRaise): a block's exit refresh lands as many levels higher as the next block leaves
unused, and a kept-exact pass (scripts/utils/rd_pass.sh) keeps those drops."""
import dataclasses
import json
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_plan_placer import _chain_graph  # noqa: E402

from perseus.plan.placer import planner  # noqa: E402

CFG = planner.PlanConfig(bootstrap_level=16, max_level=24, source_level=16, cache_read_level=17, verbose=False,
                         forbid_steps=(), raise_drop_max=5, raise_drop_search=True, raise_drop_routes=(0,), prune=True)


def _plan(tmp, name, depths, cfg=CFG):
    g = tmp / "graphs"
    shutil.rmtree(g, ignore_errors=True)
    for b, n in enumerate(depths):
        (g / f"block_{b}").mkdir(parents=True)
        nodes = _chain_graph(n)
        # a closing level cap, as a decode block's exit has (model.exit_stage)
        nodes.append({"op_type": "level_hint", "inputs": [nodes[-1]["output"], "lvl_cap(23)"], "input_levels": [23],
                      "output": "v_exit", "output_level": 23, "output_noise_level": 1, "step": "chain",
                      "args": {"cap": 23}, "output_max_abs": 1.0, "pack_period": 1})
        (g / f"block_{b}" / "graph.json").write_text(json.dumps({"version": 1, "nodes": nodes}))
    planner.plan_graph_dir(g, tmp / name, cfg)
    return [json.loads((tmp / name / f"block_{b}_placement.json").read_text()) for b in range(len(depths))]


@pytest.mark.parametrize("jobs", ["1", "3"])
def test_exit_lands_where_the_next_block_still_fits(tmp_path, monkeypatch, jobs):
    """Blocks of 7, 5 and 6 products on an 8-level chain: the refresh on block 0's exit leaves block 1 (five products)
    three spare levels, the one on block 1's exit leaves block 2 (six, the last) two."""
    monkeypatch.delenv("PLAN_EXIT_RAISE", raising=False)
    off = _plan(tmp_path, "off", (7, 5, 6))
    monkeypatch.setenv("PLAN_EXIT_RAISE", "1")
    monkeypatch.setenv("PLAN_JOBS", jobs)
    on = _plan(tmp_path, "on", (7, 5, 6))
    assert [p["raise_drop"].get(f"v_{n - 1}", 0) for p, n in zip(on, (7, 5))] == [3, 2]
    assert [p["summary"]["exit_level"] for p in on[:2]] == [19, 18]

    def count(ps):
        return sum(len(p["placements"]) + len(p["hint_fire"]) for p in ps)
    assert count(on) <= count(off)
    # the raise pass over the finished plan: the same sites and the same exits
    kept = _plan(tmp_path, "kept", (7, 5, 6), dataclasses.replace(
        CFG, keep_placements=str(tmp_path / "on"), keep_placements_exact=True))
    for a, b in zip(on, kept):
        assert a["placements"] == b["placements"]
        assert a["summary"]["exit_level"] == b["summary"]["exit_level"]
        assert all(b.get("raise_drop", {}).get(v, 0) >= k for v, k in a.get("raise_drop", {}).items())


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("PLAN_EXIT_RAISE", raising=False)
    assert not planner.exit_raise_on()
