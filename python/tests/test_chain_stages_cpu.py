"""The levels a stage of several inputs is compiled at (driver.chain_stages), on programs of a stand-in compiler."""
import types

import pytest

from perseus.impl.driver import chain_stages


def prog(inputs, outputs):
    p = types.SimpleNamespace(inputs=[(n, lv, d, 0.0) for n, (lv, d) in inputs.items()],
                              outputs=[(n, lv, d, 0.0) for n, (lv, d) in outputs.items()])
    p.output_index = lambda nm: [o[0] for o in p.outputs].index(nm)
    return p


def compiler(metas, drift=0):
    """head -> argmax -> lookup, two ciphertexts each: a stage's outputs enter one level deeper than its inputs, and only
    a first input is seeded from the stage before."""
    calls = []

    def build():
        calls.append(1)
        head = {"a": (48, 2), "b": (48 + drift * len(calls), 2)}
        am = {"x0": head["a"], "x1": metas["am"].get("x1", (26, 2))}
        z = {"z0": (30, 2), "z1": (am["x1"][0] - 18, 2)}
        lk = {"y0": z["z0"], "y1": metas["lk"].get("y1", (26, 2))}
        # the compiled order of the outputs is not the recorded one
        return {"head": prog({}, dict(reversed(head.items()))), "am": prog({**am, **metas["am"]}, z), "lk": prog({**lk, **metas["lk"]}, {})}
    return build, calls


STAGES = [("head", "am", ["a", "b"]), ("am", "lk", ["z0", "z1"])]


def test_every_input_enters_where_the_stage_before_leaves_it():
    metas = {"am": {}, "lk": {}}
    build, calls = compiler(metas)
    p = chain_stages(build, metas, STAGES)
    assert [i[1:3] for i in p["am"].inputs] == [(48, 2), (48, 2)] and [i[1:3] for i in p["lk"].inputs] == [(30, 2), (30, 2)]
    assert len(calls) <= 3


def test_one_ciphertext_compiles_once_and_no_fixpoint_raises():
    metas = {"am": {}, "lk": {}}
    build, calls = compiler(metas)
    chain_stages(build, metas, [])
    assert len(calls) == 1
    metas = {"am": {}, "lk": {}}
    with pytest.raises(RuntimeError):
        chain_stages(compiler(metas, drift=1)[0], metas, STAGES)
