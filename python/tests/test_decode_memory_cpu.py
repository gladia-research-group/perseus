"""What a streamed decode keeps on the device, sized by level: the V cache states at their reader's level, the plaintext
store in slots of the limbs each level needs."""
import os

import pytest

from perseus._paths import resolve
from perseus.impl.driver import v_state_levels
from perseus.impl.pt_classes import stage_levels, store_spare


@pytest.mark.parametrize("plan,n,want", [
    ("llama31_8b_decode_ctx512_w512", 32, {b: 32 if b in (1, 2) else 42 for b in range(32)}),
    ("gpt2_decode", 12, {b: 42 for b in range(12)}),
])
def test_v_states_sit_where_their_product_reads_them(plan, n, want, monkeypatch):
    d = resolve(f"bootstrap_placements/{plan}")
    if not os.path.exists(os.path.join(d, "block_0_placement.json")):
        pytest.skip(f"{plan} is not here")
    v_state_levels.cache_clear()
    monkeypatch.delenv("KV_V_LEVEL", raising=False)
    assert dict(enumerate(v_state_levels(d, n))) == want
    v_state_levels.cache_clear()
    monkeypatch.setenv("KV_V_LEVEL", "0")
    assert v_state_levels(d, n) == [0] * n
    v_state_levels.cache_clear()


def test_no_plan_no_levels(tmp_path):
    assert v_state_levels(str(tmp_path), 3) == [0, 0, 0]


def test_store_classes_hold_every_token():
    """Any token's values fit the classes, and the spare slots cover what a kept value's slot displaces."""
    nq, sets = 53, [{("a", 24), ("b", 42), ("c", 42)}, {("a", 24), ("d", 24), ("c", 42)}, {("e", 42), ("f", 42), ("c", 42)}]
    levels = stage_levels(sets, nq)
    rows = sorted((nq - lv for lv in levels), reverse=True)
    for s in sets:
        need = sorted((nq - lv for _k, lv in s), reverse=True)
        assert all(r >= w for r, w in zip(rows, need)) and len(need) <= len(rows)
    assert len(levels) == 3 and store_spare(sets, nq, levels) <= 1
