"""A linear encoded for the weight cache inside deferred_planes (SANA's recording twin runs its Gemma-2 encoder there):
encode(defer=False) gives its planes at once, and they load back without pickling."""
import numpy as np

from perseus.impl import pcmm


def test_encode_now_under_deferred_planes(tmp_path):
    t = 64
    nch = pcmm.Shape(t).nch
    W = np.random.default_rng(1).standard_normal((nch, 2 * nch))
    with pcmm.deferred_planes(2) as jobs:
        lin = pcmm.PcmmLinear.encode(W, t, wbits=24, defer=False)
        assert lin.Wd is not None and not jobs
        f = tmp_path / "pcmm3.npz"
        np.savez(f, Wd=lin.Wd, ws=lin.w_scale, n=np.array([lin.n_in, lin.n_out]))
    z = np.load(f)                                  # allow_pickle=False: an object array would not load
    assert np.array_equal(z["Wd"], pcmm.PcmmLinear.encode(W, t, wbits=24).Wd) and float(z["ws"]) == lin.w_scale
