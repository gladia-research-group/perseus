"""The decode block's chain switches on the numpy fake: the reciprocal's level-free negation (PF_NEG_FREE), RMSNorm's seed
map folded into its mask (RMS_AFFINE_FOLD), the inverse root applied after a linear (RMS_LATE, norm.rms_norm_late), P.V
beside the last reciprocal round (SM_PV_BESIDE). Each gives the values of the form it replaces, a level or more higher."""
import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from perseus._paths import PKG  # noqa: E402
from perseus.impl import attention, config, fake, layout, norm, poly  # noqa: E402
from perseus.impl.ops import FheOps  # noqa: E402
from perseus.impl.rt import Rt  # noqa: E402

LLAMA = PKG / "configs/model/approximation/llama31_8b_n32_ctx512_silus/configs.json"
SINK = PKG / "configs/model/approximation/gpt2_base_n32_ctx512s/configs.json"


def _rt(**switches):
    fhe, inf = fake.make_fake(complex_payload=True)
    rt = Rt(FheOps(inf, fake.core, fhe.unit), layout.Dims.from_inf(inf))
    for k, v in switches.items():
        assert hasattr(rt.ops, k)
        setattr(rt.ops, k, v)
    return rt, inf


def test_switches_are_off_by_default(monkeypatch):
    for k in ("PF_NEG_FREE", "RMS_AFFINE_FOLD", "RMS_LATE", "SM_PV_BESIDE"):
        monkeypatch.delenv(k, raising=False)
    ops = _rt()[0].ops
    assert not (ops.neg_free or ops.rms_affine_fold or ops.rms_late or ops.pv_beside)


@pytest.mark.parametrize("site", ["layers.3.ln1", "layers.5.ln2", "layers.30.ln1"])
@pytest.mark.parametrize("where", [0.1, 0.9])
def test_rms_forms(site, where):
    cfg = dataclasses.replace(config.load_configs(str(LLAMA)).norm[site], spru=0)
    assert cfg.cheb_nr_iters == 0
    target = cfg.cheb_lo + where * (cfg.cheb_hi - cfg.cheb_lo)          # the mean square of c x, inside the seed's band

    def run(form, hints=True, **sw):
        rt, inf = _rt(ln_cheb=True, **sw)
        if not hints:                       # no refresh: the output's level is the form's depth
            rt.ops.bootstrap_hint = lambda a, *_: a
        x = np.random.default_rng(3).standard_normal(inf.size.dim)
        x *= np.sqrt(target / cfg.c_eff_sq(5) / np.mean(x * x))
        ct = fake.core.encode_token_input(inf, x)
        ct.level = 2
        y = form(rt, ct)
        return np.asarray(fake.core.decode_token_output(inf, y)), y.level, x

    want, lv, x = run(lambda rt, ct: norm.rms_norm(rt, ct, cfg, 5), hints=False)
    fold, lf, _ = run(lambda rt, ct: norm.rms_norm(rt, ct, cfg, 5), hints=False, rms_affine_fold=True)
    late, _, _ = run(lambda rt, ct: rt.ops.mult(*norm.rms_norm_late(rt, ct, cfg, 5)))
    tol = dict(rtol=0, atol=1e-10 * np.abs(want).max())
    np.testing.assert_allclose(fold, want, **tol)
    np.testing.assert_allclose(late, want, **tol)
    assert lf < lv, "the folded map saves its level"
    exact = cfg.inv_out_scale * x / np.sqrt(np.mean(x * x) + cfg.epsilon)
    np.testing.assert_allclose(fold, exact, rtol=0, atol=1e-2 * np.abs(exact).max())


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
    """The output of softmax and P.V on kc random keys, and the levels of (P.V's output, the numerator)."""
    rt, _inf = _rt(sm_den_recip=True, sm_periodic=True, sm_periodic_general=True, sm_fold=True, sm_cheb_gs=True,
                   hrs_pack=True, kv_lanes=True, cheb_bsgs=True, **sw)
    ops, d = rt.ops, rt.dims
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
    beside = attention._pv_beside(rt, cfg, kc)
    probs = attention.softmax_thor(rt, scores, cfg, kc, True, beside)
    z, recip = probs if beside else (probs, None)
    out = attention.complex_softmax_v(rt, kv, z, recip=recip)
    return out.vec, beside, ops.n_bootstraps


@pytest.mark.parametrize("kc", [65, 200])
def test_pv_beside_the_reciprocal(kc):
    want, off, _ = _attention(kc)
    got, on, _ = _attention(kc, pv_beside=True)
    neg, _, _ = _attention(kc, neg_free=True)
    assert on and not off
    tol = dict(rtol=0, atol=1e-10 * np.abs(want).max())
    np.testing.assert_allclose(got, want, **tol)
    np.testing.assert_allclose(neg, want, **tol)
    assert np.abs(want).max() > 1e-3


def test_pv_beside_needs_the_periodic_path():
    rt, _ = _rt(pv_beside=True, sm_periodic=False)
    cfg = config.load_configs(str(SINK)).softmax["transformer.h.3.attn"]
    assert not attention._pv_beside(rt, cfg, 65)
