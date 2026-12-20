"""What a streamed decode keeps on the device, sized by level: the plaintext store in slots of the limbs each level
needs (the V cache states' levels: test_v_state_levels_cpu.py)."""
from perseus.impl.pt_classes import stage_levels, store_spare


def test_store_classes_hold_every_token():
    """Any token's values fit the classes, and the spare slots cover what a kept value's slot displaces."""
    nq, sets = 53, [{("a", 24), ("b", 42), ("c", 42)}, {("a", 24), ("d", 24), ("c", 42)}, {("e", 42), ("f", 42), ("c", 42)}]
    levels = stage_levels(sets, nq)
    rows = sorted((nq - lv for lv in levels), reverse=True)
    for s in sets:
        need = sorted((nq - lv for _k, lv in s), reverse=True)
        assert all(r >= w for r, w in zip(rows, need)) and len(need) <= len(rows)
    assert len(levels) == 3 and store_spare(sets, nq, levels) <= 1
