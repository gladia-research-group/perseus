"""SoftmaxCfg.shift_vec: a public vector a_h off every key and b_h + g_h ln kc off the score mask move each head's whole
row, which a softmax does not see: the attention output is the exact softmax's with one reciprocal round, on the numpy
fake, through the bucket and the diagonal K cache, with RoPE; the plain prefix holds the shifted keys."""
import dataclasses
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from perseus.impl import attention, config, fake, layout, smcheb  # noqa: E402
from perseus.impl.ops import FheOps  # noqa: E402
from perseus.impl.rt import Rt  # noqa: E402

GEOM = dict(N=8192, hid=1024, dim=1024, H=8, H_real=8, E=1024, E_real=1024)      # t 8, tH 64, d_head 128
FREQ = 10000.0 ** (-np.arange(64) / 64)
CAP = 128


def _cfg(rng, quad=False, half=False):
    h = 2.5
    c = np.polynomial.chebyshev.Chebyshev.interpolate(np.exp, 8, domain=[-h, h]).coef
    lo, hi = math.exp(-12.0), math.exp(1.5)
    mid = 1.5 - 16 * h
    a0, b0 = smcheb.cheb_seed(lo, hi)
    two = {}
    if half:        # the same rows: ln S_h' = ln sqrt(2) S_h in [ln S / 2, (ln S + ln 128) / 2] + ln 2 / 2
        lo, hi = math.exp(-6.0 + 0.34), math.exp(0.75 + 2.43 + 0.35)
        a0, b0 = smcheb.cheb_seed(lo, hi)
        two = dict(half_first=int(half), half_mu=0.25, half_gain=4.0 if half == 2 else 1.0, **({'recip_mu': 1.0} if half == 2 else {}), init_alpha=a0, init_beta=b0, recip_iters_cheb=(smcheb.k_for(lo, hi, 0.3), 12), recip_targets=(0.3, 1e-6))
    return config.SoftmaxCfg(
        **{f.name: f.default for f in dataclasses.fields(config.SoftmaxCfg) if f.default is not dataclasses.MISSING}
        | dict(cheb_coeffs=tuple(c * math.exp(mid / 16)), cheb_a=-h, cheb_b=h, clip_lo=mid - 16 * h, clip_hi=1.5, log2delta1=4,
               log2delta2=0, init_alpha=a0, init_beta=b0, refine_alpha=(), refine_beta=(), per_step_refine_iters=(),
               poly_coeffs=(), gs_iters_scaled=0, gs_iters_refine_scaled=0,
               recip_iters_cheb=(smcheb.k_for(lo, hi, 1e-6),), recip_targets=(1e-6,), recip_mu=0.0625, exp_mask_fold=2, ref_window=CAP,
               shift_vec=tuple(0.2 * rng.standard_normal(8 * 128)), shift_bias=tuple(3.0 + rng.random(8)),
               shift_lnkc=tuple(0.5 + rng.random(8)), shift_quad=tuple(0.03 * rng.standard_normal(8 * 64)) if quad else ()) | two)


def _rot(x, p):
    y, a = x.copy(), p * FREQ
    y[:, :64], y[:, 64:] = x[:, :64] * np.cos(a) - x[:, 64:] * np.sin(a), x[:, 64:] * np.cos(a) + x[:, :64] * np.sin(a)
    return y


def _run(kc, diag, monkeypatch, quad=False, seed=2, beside=False, half=False):
    monkeypatch.setenv("SM_KDIAG", "64" if diag else "0")
    monkeypatch.setenv("SM_CHEB_GS", "1")
    fhe, inf = fake.make_fake(complex_payload=True, **GEOM)
    rt = Rt(FheOps(inf, fake.core, fhe.unit), layout.Dims.from_inf(inf))
    ops, d = rt.ops, rt.dims
    ops.sm_den_recip = ops.sm_periodic = ops.sm_periodic_general = ops.sm_fold = ops.sm_cheb_gs = ops.kv_lanes = True
    ops.pv_beside = beside
    rng = np.random.default_rng(seed)
    cfg = _cfg(rng, quad, half)
    kv = attention.ComplexKVCache(d.d_head, shift=("b0", attention.shift_slots(d, cfg)))
    rope = attention.Rope(FREQ)
    inter = lambda x: layout.rearrange_qkv_biases(x.ravel(), d.H)
    K, V = 0.5 * rng.standard_normal((kc, 8, 128)), rng.standard_normal((kc, 8, 128))
    for p in range(kc):
        attention.cache_kv_push_packed_complex(
            rt, kv, fake.FakeCt(np.repeat(inter(K[p]), d.t) + 1j * np.repeat(inter(V[p]), d.t), 34), rope=rope, pos=p)
    q = 2.0 * rng.standard_normal((8, 128))
    s = attention.complex_qkt(rt, kv, fake.FakeCt(layout.lane_vec(inter(q), d.N, d.t), 34), attention.sm_fold_affine(rt, cfg)[0],
                              rope=rope, pos=kc - 1, cfg=cfg)
    if quad:        # mha's own steps: the query, q.K^T, the square
        al = attention.sm_fold_affine(rt, cfg)[0]
        q1 = attention.qkt_query(rt, fake.FakeCt(layout.lane_vec(inter(q), d.N, d.t), 34), cfg, kc, rope, kc - 1)
        s1 = attention._shift_quad(rt, attention.complex_qkt(rt, kv, q1, al, cfg=cfg, prepared=True), q1, cfg, kc, al)
        np.testing.assert_allclose(s1.vec, s.vec, rtol=0, atol=1e-9)
        assert ops.level(s1) == ops.level(s)
    on = attention._pv_beside(rt, cfg, kc)
    assert on == beside
    probs = attention.softmax_thor(rt, s, cfg, kc, True, on)
    probs, recip = probs if on else (probs, None)
    out = attention.complex_softmax_v(rt, kv, probs, attention._key_lanes(d, cfg, kc), recip=recip).vec.real
    # the exact softmax
    r, qr = np.stack([_rot(K[p], p) for p in range(kc)]), _rot(q, kc - 1)
    e = np.exp(sc := np.einsum("hd,phd->ph", qr, r) / math.sqrt(128))
    want = inter(np.einsum("ph,phd->hd", e / e.sum(0), V))
    a = np.asarray(cfg.shift_vec).reshape(8, 128)
    w = np.tile(np.asarray(cfg.shift_quad or [0] * 512).reshape(8, 64), 2)
    L = np.log(e.sum(0)) - (q * q * w).sum(1) / 128 - (qr * a).sum(1) / math.sqrt(128) - np.asarray(cfg.shift_bias) - np.asarray(cfg.shift_lnkc) * math.log(kc)
    lo, hi = (math.exp(-12.0), math.exp(1.5)) if half else smcheb.band_from_seed(cfg.init_alpha, cfg.init_beta)
    assert np.all((L > math.log(lo)) & (L < math.log(hi))), "the test's rows leave the band"
    return out[np.arange(d.hid) * d.t], want, kv, (d, K, V, rope, cfg)


@pytest.mark.parametrize("diag", [False, True])
@pytest.mark.parametrize("kc", [1, 2, 9, 40, 65, 128])
@pytest.mark.parametrize("quad", [False, True])
def test_the_exact_softmax(monkeypatch, kc, diag, quad):
    got, want, _, _ = _run(kc, diag, monkeypatch, quad)
    np.testing.assert_allclose(got, want, rtol=0, atol=2e-4)


@pytest.mark.parametrize("kc", [9, 128])
def test_the_values_beside_the_reciprocal(monkeypatch, kc):
    got, want, _, _ = _run(kc, True, monkeypatch, True, beside=True)
    np.testing.assert_allclose(got, want, rtol=0, atol=2e-4)


@pytest.mark.parametrize("beside", [False, True])
@pytest.mark.parametrize("kc", [1, 9, 128])
@pytest.mark.parametrize("half", [1, 2])
def test_two_divisions_on_the_row(monkeypatch, kc, beside, half):
    got, want, _, _ = _run(kc, True, monkeypatch, True, beside=beside, half=half)
    np.testing.assert_allclose(got, want, rtol=0, atol=2e-4)


def test_the_plain_prefix_is_the_pushed_cache(monkeypatch):
    from perseus.decoder import prefix
    _, _, kv, (d, K, V, rope, cfg) = _run(48, True, monkeypatch)
    inter = lambda x: layout.rearrange_qkv_biases(x.ravel(), d.H)
    plain = prefix.plain_cache_n(d, [inter(k) for k in K], [inter(v) for v in V], "cachemir_complex", rope,
                                 shift=("b0", attention.shift_slots(d, cfg)))
    for a, b in zip(plain.k_buckets, kv.k_buckets):
        np.testing.assert_allclose(b.vec, a, rtol=0, atol=1e-10)


def test_the_square_costs_no_level(monkeypatch):
    lv = {}
    for diag in (False, True):
        for quad in (False, True):
            seen, f = [], attention.softmax_thor
            monkeypatch.setattr(attention, "softmax_thor", lambda rt, s, *a, **k: (seen.append(rt.ops.level(s)), f(rt, s, *a, **k))[1])
            _run(65, diag, monkeypatch, quad)
            monkeypatch.setattr(attention, "softmax_thor", f)
            lv[diag, quad] = seen[0]
    assert len(set(lv.values())) == 1, lv


def test_the_cache_and_the_config_agree(monkeypatch):
    cfg = _cfg(np.random.default_rng(0))
    with pytest.raises(ValueError, match="disagree"):
        attention._shift_check(cfg, attention.ComplexKVCache(128), 4)
    with pytest.raises(ValueError, match="covers"):
        attention._shift_check(cfg, attention.ComplexKVCache(128, shift=("b", 0)), CAP + 1)
    attention._shift_check(None, attention.ComplexKVCache(128), 4)
