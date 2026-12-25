"""The prefill's level-saving forms on the numpy fake: PF_NORM_FOLD (the seed's input map on the statistic's masks) and
PF_SM_BESIDE (P.V on the last round's scores, its sum times their reciprocal). The same outputs, no deeper."""
import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from perseus._paths import PKG  # noqa: E402

from perseus.impl import blocked, config, fake, layout, prefill, smcheb  # noqa: E402
from perseus.impl.ops import FheOps  # noqa: E402
from perseus.impl.rt import Rt  # noqa: E402

CFG = PKG / "configs/model/approximation/gpt2_base_n32/configs.json"
DIMS = dict(N=4096, hid=256, dim=192, H=4, H_real=3, E=512, E_real=384)


def _rt(**dims):
    fhe, inf = fake.make_fake(complex_payload=True, limit=400, **dims)      # no refresh: the bare depth
    fhe.slots = None
    return Rt(FheOps(inf, fake.core, fhe.unit), layout.Dims.from_inf(inf))


@pytest.mark.parametrize("rms", [False, True])
@pytest.mark.parametrize("zladder", [0, 1])
@pytest.mark.parametrize("T", [40, 180])
def test_norm_fold(T, zladder, rms):
    rows = np.random.default_rng(T).standard_normal((T, 192)) * 0.8 + 0.1
    cfg = dataclasses.replace(config.load_configs(str(CFG)).block(0)[0], zladder=zladder, cheb_nr_iters=0)
    res = []
    for fold in (False, True):
        rt = _rt(**DIMS)
        rt.ops.pf_norm_fold = fold
        B = blocked.Blocks(rt.dims, nch=64)
        ch = prefill.Chunks(T, B.t)
        out = blocked.norm_blocked(rt, blocked.encode_blocked(rt, rows, ch, B), cfg, ch, B, rms=rms)
        res.append((blocked.decrypt_blocked(rt, out, ch, B, 192), max(c.level for r in out for c in r)))
    np.testing.assert_allclose(res[1][0], res[0][0], rtol=1e-7, atol=1e-7)
    assert res[1][1] < res[0][1]


@pytest.mark.parametrize("hpack", [False, True])
@pytest.mark.parametrize("T,bidir", [(128, True), (100, True), (96, False)])
def test_softmax_beside(T, bidir, hpack, monkeypatch):
    for name, v in dict(_PACK=3, _BSGS=True, _WROT=27, _SM_HPACK=hpack).items():
        monkeypatch.setattr(prefill, name, v)
    dims = dict(N=8192, hid=128, dim=64 if hpack else 128, H=2, H_real=1 if hpack else 2)
    sm = config.load_configs(str(CFG)).block(0)[2]
    res = []
    for beside in (False, True):
        rt = _rt(**dims)
        rt.ops.sm_cheb_gs, rt.ops.pf_sm_beside = True, beside
        d, ch, rng = rt.dims, prefill.Chunks(T, rt.dims.t, bidir=bidir), np.random.default_rng(T)

        def dense():
            M, out = rng.standard_normal((T, d.hid)), []
            M[:, np.arange(d.hid) % d.H >= d.H_real] = 0.0
            for c in range(ch.n_ct):
                vec = np.zeros(d.N, dtype=np.complex128)
                for half in (0, 1):
                    for lane, p in enumerate(ch.lanes(2 * c + half)):
                        vec[np.arange(d.hid) * d.t + lane] += 0.25 * (1j if half else 1.0) * M[p]
                out.append(fake.FakeCt(vec, 30))
            return out
        O = prefill.prefill_attention(rt, dense(), dense(), dense(), sm, ch)
        res.append((np.concatenate([o.vec for o in O]), max(o.level for o in O)))
    assert np.abs(res[0][0]).max() > 1e-3
    np.testing.assert_allclose(res[1][0], res[0][0], atol=1e-9)
    assert res[1][1] <= res[0][1]
    print("levels", res[0][1], res[1][1])


@pytest.mark.parametrize("hpack", [False, True])
@pytest.mark.parametrize("beside", [False, True])
def test_shifted_softmax(hpack, beside, monkeypatch):
    """SoftmaxCfg.shift_vec / shift_bias in a bidirectional prefill: the scores' exact softmax over V."""
    for name, v in dict(_PACK=3, _BSGS=True, _WROT=27, _SM_HPACK=hpack).items():
        monkeypatch.setattr(prefill, name, v)
    T, Hr = 100, 1 if hpack else 2
    rt = _rt(N=8192, hid=128, dim=64 * Hr, H=2, H_real=Hr)
    rt.ops.sm_cheb_gs, rt.ops.pf_sm_beside = True, beside
    d, ch, rng = rt.dims, prefill.Chunks(T, rt.dims.t, bidir=True), np.random.default_rng(3)
    x = np.linspace(-0.5, 0.5, 200)                                # e^(16 x) as p(x)^8
    p = np.polynomial.chebyshev.chebfit(2 * x, np.exp(x), 9)
    a, b = smcheb.cheb_seed(0.5, 60.0)
    k = [smcheb.k_for(0.5, 60.0, 0.1), max(smcheb.k_for(*smcheb.refine_band(kc, 0.1), 1e-9) for kc in smcheb.KC_DESIGN)]
    base = config.load_configs(str(CFG)).block(0)[2]
    sm = dataclasses.replace(base, clip_lo=-8.0, clip_hi=8.0, cheb_coeffs=tuple(p), cheb_a=-0.5, cheb_b=0.5, log2delta1=3, log2delta2=1,
                             init_alpha=a, init_beta=b, recip_iters_cheb=tuple(k), recip_targets=(0.1, 1e-9), exp_mask_fold=2,
                             shift_vec=tuple(rng.standard_normal(Hr * d.d_head_real) * 0.5),
                             shift_bias=tuple(3.0 + np.arange(Hr) * 0.5), ref_window=T)
    H, dh = d.H, d.d_head
    q, k_, v = (rng.standard_normal((T, d.hid)) * 0.5 for _ in range(3))

    def dense(M):
        out = []
        for c in range(ch.n_ct):
            vec = np.zeros(d.N, dtype=np.complex128)
            for half in (0, 1):
                for lane, pos in enumerate(ch.lanes(2 * c + half)):
                    vec[np.arange(d.hid) * d.t + lane] += 0.5 * (1j if half else 1.0) * M[pos] * (np.arange(d.hid) % H < Hr)
            out.append(fake.FakeCt(vec, 30))
        return out
    O = prefill.prefill_attention(rt, dense(q), dense(k_), dense(v), sm, ch)
    got = prefill.decrypt_prompt(rt, O, ch, d.hid)
    for h in range(Hr):
        cols = np.arange(dh) * H + h
        s = q[:, cols] @ k_[:, cols].T / np.sqrt(d.d_head_real)
        w = np.exp(s - s.max(1, keepdims=True))
        np.testing.assert_allclose(got[:, cols], w / w.sum(1, keepdims=True) @ v[:, cols], atol=1e-4)
