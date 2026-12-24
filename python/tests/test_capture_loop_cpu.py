"""The argmax's recording sizes every ciphertext's refreshes for the winner (perseus.decoder.capture_loop)."""
import numpy as np
import pytest

from perseus.decoder.capture_loop import largest, winners


@pytest.mark.parametrize("top", [3, 70000, 151935])
def test_the_winner_visits_every_ciphertext_once(top):
    row = np.random.default_rng(0).standard_normal(151936)
    row[top] = 20.0
    rows = winners(row, 65536)
    assert sorted(int(np.argmax(r)) // 65536 for r in rows) == [0, 1, 2]
    assert rows[0] is row and all(np.array_equal(np.sort(r), np.sort(row)) for r in rows)


def test_one_ciphertext_is_recorded_once():
    assert len(winners(np.arange(49152.0), 65536)) == 1


def test_largest_keeps_each_nodes_largest_magnitude():
    g = lambda *m: {"nodes": [{"op_type": "hint", "output": f"v{i}", "output_level": 24, "output_max_abs": x} for i, x in enumerate(m)]}
    assert [n["output_max_abs"] for n in largest(g(1.72, 0.027), [g(0.03, 1.7)])["nodes"]] == [1.72, 1.7]
    with pytest.raises(RuntimeError):
        largest(g(1.0), [g(1.0, 2.0)])
