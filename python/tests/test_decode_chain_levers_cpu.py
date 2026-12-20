"""The decode block's chain switches on the numpy fake: the reciprocal's level-free negation (PF_NEG_FREE) gives the
values of the form it replaces, in the Goldschmidt recursion and through the attention's softmax and P.V."""
import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from perseus._paths import PKG  # noqa: E402
from perseus.impl import attention, config, fake, layout, poly  # noqa: E402
from perseus.impl.ops import FheOps  # noqa: E402
from perseus.impl.rt import Rt  # noqa: E402

SINK = PKG / "configs/model/approximation/gpt2_base_n32_ctx512s/configs.json"


def _rt(**switches):
    fhe, inf = fake.make_fake(complex_payload=True)
    rt = Rt(FheOps(inf, fake.core, fhe.unit), layout.Dims.from_inf(inf))
    for k, v in switches.items():
        assert hasattr(rt.ops, k)
        setattr(rt.ops, k, v)
    return rt, inf


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("PF_NEG_FREE", raising=False)
    assert not _rt()[0].ops.neg_free


def test_level_free_negation_in_the_reciprocal():
    out = {}
    for free in (False, True):
        rt, inf = _rt(neg_free=free)
        calls, negate = [], inf.fhe.negate
        inf.fhe.negate = lambda a: calls.append(1) or negate(a)       # on the device: a constant product, a level
        D = fake.FakeCt(np.full(inf.slots, 0.7), 2)
        num = fake.FakeCt(np.linspace(-1.0, 1.0, inf.slots), 2)
        out[free] = poly.goldschmidt_recip(rt.ops, D, 2.0, 1.0, 5, cheb=((1.0,) * 5, 1.0), num=num)
        assert bool(calls) != free
    np.testing.assert_allclose(out[True].vec, out[False].vec, rtol=0, atol=1e-12)
    np.testing.assert_allclose(out[True].vec.real, np.linspace(-1.0, 1.0, inf.slots) / 0.7, rtol=0, atol=1e-6)


def _attention(kc, **sw):
    """The output of softmax and P.V on kc random keys."""
    rt, _inf = _rt(sm_den_recip=True, sm_periodic=True, sm_periodic_general=True, sm_fold=True, sm_cheb_gs=True,
                   hrs_pack=True, kv_lanes=True, cheb_bsgs=True, **sw)
    d = rt.dims
    cfg = dataclasses.replace(config.load_configs(str(SINK)).softmax["transformer.h.3.attn"], key_lanes=0, pair_heads=0)
    rng = np.random.default_rng(41)
    kv = attention.ComplexKVCache(d.d_head, centre=True)
    pad = (np.arange(d.hid) % d.H) >= d.H_real
    for _ in range(kc):
        k, v = rng.standard_normal(d.hid) * 0.4, rng.standard_normal(d.hid) * 0.5
        k[pad] = v[pad] = 0.0
        attention.cache_kv_push_packed_complex(rt, kv, fake.FakeCt(np.repeat(k, d.t) + 1j * np.repeat(v, d.t), 34))
    q = rng.standard_normal(d.hid) * 0.4
    q[pad] = 0.0
    scores = attention.complex_qkt(rt, kv, fake.FakeCt(layout.lane_vec(q, d.N, d.t), 34),
                                   attention.sm_fold_affine(rt, cfg)[0], cfg=cfg)
    probs = attention.softmax_thor(rt, scores, cfg, kc, True)
    return attention.complex_softmax_v(rt, kv, probs).vec


@pytest.mark.parametrize("kc", [65, 200])
def test_level_free_negation_in_attention(kc):
    want = _attention(kc)
    got = _attention(kc, neg_free=True)
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-10 * np.abs(want).max())
    assert np.abs(want).max() > 1e-3
