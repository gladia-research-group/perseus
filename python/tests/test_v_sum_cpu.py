"""IMPL_V_SUM: the cachemir_complex V cache summed into one state (attention._v_sum) gives the same P.V as the d_head/2
pair buckets on the one-group tH-periodic attention (SM_PERIODIC=1), with one cached V ciphertext and one mask product
per push; off the one-group path it refuses rather than read a summed cache as buckets."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from perseus._paths import PKG  # noqa: E402
from perseus.impl import attention, config, fake, layout  # noqa: E402
from perseus.impl.ops import FheOps  # noqa: E402
from perseus.impl.rt import Rt  # noqa: E402


def _rt():
    fhe, inf = fake.make_fake(complex_payload=True)
    return Rt(FheOps(inf, fake.core, fhe.unit), layout.Dims.from_inf(inf))


def _cfg():
    return config.load_configs(str(PKG / "configs/model/approximation/gpt2_base/configs.json")).softmax["transformer.h.0.attn"]


def _run(v_sum, kc, kv_lanes, monkeypatch):
    monkeypatch.setenv("IMPL_V_SUM", "1" if v_sum else "0")
    rt = _rt()
    rt.ops.sm_den_recip = rt.ops.sm_periodic = rt.ops.sm_fold = True
    rt.ops.kv_lanes = kv_lanes
    d = rt.dims
    rng = np.random.default_rng(41)
    kv = attention.ComplexKVCache(d.d_head)
    for _ in range(kc):
        k, v = rng.standard_normal(d.hid) * 0.5, rng.standard_normal(d.hid) * 0.5
        for arr in (k, v):
            arr[(np.arange(d.hid) % d.H) >= d.H_real] = 0.0
        attention.cache_kv_push_packed_complex(rt, kv, fake.FakeCt(np.repeat(k, d.t) + 1j * np.repeat(v, d.t), 34))
    q = rng.standard_normal(d.hid)
    q[(np.arange(d.hid) % d.H) >= d.H_real] = 0.0
    cfg = _cfg()
    a = attention.sm_fold_affine(rt, cfg)[0]
    scores = attention.complex_qkt(rt, kv, fake.FakeCt(layout.lane_vec(q, d.N, d.t), 34), a)
    probs = attention.softmax_thor(rt, scores, cfg, kc, folded=True)
    out = attention.complex_softmax_v(rt, kv, probs)
    return out.vec, kv, attention.sm_periodic(rt, kc), d


@pytest.mark.parametrize("kv_lanes", [False, True])
@pytest.mark.parametrize("kc", [1, 2, 7, 16])
def test_v_sum_matches_buckets(kc, kv_lanes, monkeypatch):
    o0, kv0, per, d = _run(False, kc, kv_lanes, monkeypatch)
    if kc > d.t or per != 1:
        pytest.skip("past one group")
    o1, kv1, _, _ = _run(True, kc, kv_lanes, monkeypatch)
    np.testing.assert_allclose(np.real(o1), np.real(o0), rtol=1e-9, atol=1e-12)
    assert kv1.v_summed and sum(b is not None for b in kv1.v_buckets) == 1
    assert sum(b is not None for b in kv0.v_buckets) == d.d_head_real // 2
    # the summed bucket is the buckets' sum
    np.testing.assert_allclose(kv1.v_buckets[0].vec, sum(b.vec for b in kv0.v_buckets if b is not None),
                               rtol=1e-9, atol=1e-12)


def test_v_sum_step_masks_one_item(monkeypatch):
    monkeypatch.setenv("IMPL_V_SUM", "1")
    rt = _rt()
    rt.ops.sm_den_recip = rt.ops.sm_periodic = rt.ops.sm_fold = rt.ops.kv_lanes = True
    on = attention.complex_attention_step_masks(rt, _cfg(), 3, 2)
    monkeypatch.setenv("IMPL_V_SUM", "0")
    off = attention.complex_attention_step_masks(rt, _cfg(), 3, 2)
    vpair = [k for k, _ in off if k[0] in ("v.cpc", "v.cpc.l")]
    vsum = [k for k, _ in on if k[0] in ("v.cpc.sum", "v.cpc.l.sum")]
    assert len(vpair) == rt.dims.d_head_real // 2 and len(vsum) == 1
    assert len(on) == len(off) - len(vpair) + 1
    # the summed mask is the pair masks' sum
    b_on = dict(on)[vsum[0]]()
    b_off = sum(b() for k, b in off if k in vpair)
    np.testing.assert_allclose(b_on, b_off, rtol=0, atol=0)
