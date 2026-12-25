"""SM_KDIAG (attention._kdiag_push / _kdiag_qkt): the K cache by diagonal gives today's bucket scores, at cache counts of
every period, through the plain push and the numpy fake, with rotation steps the layout's sessions already have."""
import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from perseus.impl import attention, fake, layout  # noqa: E402
from perseus.impl.ops import FheOps  # noqa: E402
from perseus.impl.rt import Rt  # noqa: E402

GEOM = dict(N=8192, hid=1024, dim=1024, H=8, H_real=8, E=1024, E_real=1024)      # t 8, tH 64, 128 feature blocks


# a softmax centred on key 0 only (the sink), as the Llama decode's blocks
CENTRED = types.SimpleNamespace(ref_keys=(attention.REF_SINK,) * GEOM["H"], ref_window=1 << 20, pair_heads=0, key_lanes=0, ref_kinds=())


def _run(kcs, diag, monkeypatch, centre=False, seed=5):
    monkeypatch.setenv("SM_KDIAG", "64" if diag else "0")
    fhe, inf = fake.make_fake(complex_payload=True, **GEOM)
    rt = Rt(FheOps(inf, fake.core, fhe.unit), layout.Dims.from_inf(inf))
    ops, d = rt.ops, rt.dims
    ops.sm_periodic = ops.sm_periodic_general = ops.kv_lanes = True
    rng = np.random.default_rng(seed)
    kv, out = attention.ComplexKVCache(d.d_head, centre=centre), {}
    q = rng.standard_normal(d.hid)
    rope = attention.Rope(10000.0 ** (-np.arange(d.d_head // 2) / (d.d_head // 2)))
    for n in range(1, max(kcs) + 1):
        k, v = rng.standard_normal(d.hid), rng.standard_normal(d.hid)
        attention.cache_kv_push_packed_complex(rt, kv, fake.FakeCt(np.repeat(k, d.t) + 1j * np.repeat(v, d.t), 34),
                                               rope=rope, pos=n - 1)
        if n in kcs:
            assert not diag or n <= attention._KDIAG_FROM or (len(kv.k_buckets), len(kv.k_pend)) == (32, 0)
            out[n] = attention.complex_qkt(rt, kv, fake.FakeCt(layout.lane_vec(q, d.N, d.t), 34), 0.7, rope=rope, pos=n - 1, cfg=CENTRED if centre else None).vec
    return out


@pytest.mark.parametrize("centre", [False, True])
def test_scores_match_the_buckets(monkeypatch, centre):
    kcs = (1, 7, 8, 9, 17, 40, 41, 42, 49, 64, 65, 100, 128, 129, 256, 257, 449, 500, 512)
    want, got = (_run(kcs, x, monkeypatch, centre) for x in (False, True))
    for n in kcs:
        assert np.abs(want[n]).max() > 1e-3 or (centre and n == 1)      # key 0 alone, centred: 0
        np.testing.assert_allclose(got[n], want[n], rtol=0, atol=1e-11 * max(1.0, np.abs(want[n]).max()), err_msg=str(n))


def test_scores_leave_at_the_buckets_level(monkeypatch):
    """The second push mask takes the level of the scores' mask: the stored states sit one unit deeper, the scores leave
    where the buckets' do."""
    lv = {}
    for diag in (False, True):
        monkeypatch.setenv("SM_KDIAG", "64" if diag else "0")
        fhe, inf = fake.make_fake(complex_payload=True, **GEOM)
        rt = Rt(FheOps(inf, fake.core, fhe.unit), layout.Dims.from_inf(inf))
        ops, d = rt.ops, rt.dims
        ops.sm_periodic = ops.sm_periodic_general = ops.kv_lanes = True
        rng, kv = np.random.default_rng(1), attention.ComplexKVCache(d.d_head)
        for n in range(48):
            x = np.repeat(rng.standard_normal(d.hid), d.t) + 1j * np.repeat(rng.standard_normal(d.hid), d.t)
            attention.cache_kv_push_packed_complex(rt, kv, fake.FakeCt(x, 34))
            assert n >= attention._KDIAG_FROM or len(kv.k_buckets) == (n + 1) // 16
        s = attention.complex_qkt(rt, kv, fake.FakeCt(layout.lane_vec(rng.standard_normal(d.hid), d.N, d.t), 24), 1.0)
        lv[diag] = [(ops.level(c), ops.noise_deg(c)) for c in (kv.k_buckets[0], s)]
        unit = ops.unit
    # no mask tells the scores' period (6 groups, Gp 8): stamped, the refreshes down the softmax route by it
    assert s.period == 8 * d.tH
    assert lv[True][1] == lv[False][1]
    assert lv[True][0] == (lv[False][0][0] + unit, lv[False][0][1])


def test_the_read_is_as_wide_as_the_keys(monkeypatch):
    """Products of a read: half the period of the groups held, at least _KDIAG_B; the push's masks do not depend on it."""
    monkeypatch.setenv("SM_KDIAG", "64")
    fhe, inf = fake.make_fake(complex_payload=True, **GEOM)
    rt = Rt(FheOps(inf, fake.core, fhe.unit), layout.Dims.from_inf(inf))
    ops, d = rt.ops, rt.dims
    ops.sm_periodic = ops.sm_periodic_general = ops.kv_lanes = True
    kv, n = attention.ComplexKVCache(d.d_head), []
    kv.k_buckets = [fake.FakeCt(np.zeros(d.N), 24) for _ in range(32)]
    many = ops.mult_add_many
    monkeypatch.setattr(ops, "mult_add_many", lambda acc, vs, ss: (n.append(len(vs) + 1), many(acc, vs, ss))[1])
    for kc, want in ((41, 8), (128, 8), (129, 16), (256, 16), (257, 32), (512, 32)):
        kv.k_count = kc
        n.clear()
        attention.complex_qkt(rt, kv, fake.FakeCt(np.zeros(d.N), 24), 1.0)
        assert sum(n) == want
    assert {k for g in range(64) for k, _ in attention._kdiag_mask_items(d, 64, g)} == {("kpush.diag", 64, h) for h in range(64)}


def test_no_new_rotation_keys():
    from perseus.decoder import env
    d = layout.Dims(32768, 4096, 4096, 32, 32, 16384, 14336)
    have = set(env.rot_steps(d))
    B = attention._KDIAG_B
    need = {2 * a * d.tH for a in range(1, B)} | {2 * b * B * d.tH for b in range(1, 4)} | {d.tH, 32 * d.tH, 64 * d.tH, d.N // 2}
    assert not {s for s in need if s % d.N not in have and s not in have}


def test_the_plain_prefix_is_the_pushed_cache(monkeypatch):
    """prefix.plain_cache_n (no KV_LANES there) and the fake's pushes leave the same 32 ciphertexts' values."""
    from perseus.decoder import prefix
    monkeypatch.setenv("SM_KDIAG", "64")
    fhe, inf = fake.make_fake(complex_payload=True, **GEOM)
    rt = Rt(FheOps(inf, fake.core, fhe.unit), layout.Dims.from_inf(inf))
    ops, d = rt.ops, rt.dims
    ops.sm_periodic = ops.sm_periodic_general = ops.kv_lanes = True
    rng = np.random.default_rng(3)
    ks, vs = rng.standard_normal((48, d.hid)), rng.standard_normal((48, d.hid))
    kv = attention.ComplexKVCache(d.d_head)
    for k, v in zip(ks, vs):
        attention.cache_kv_push_packed_complex(rt, kv, fake.FakeCt(np.repeat(k, d.t) + 1j * np.repeat(v, d.t), 34))
    plain = prefix.plain_cache_n(d, list(ks), list(vs), "cachemir_complex")
    assert len(plain.k_buckets) == len(kv.k_buckets) == 32
    for a, b in zip(plain.k_buckets, kv.k_buckets):
        np.testing.assert_allclose(b.vec, a, rtol=0, atol=1e-10)


def test_a_full_cache_refuses(monkeypatch):
    with pytest.raises(ValueError, match="holds 512 keys"):
        _run((513,), True, monkeypatch)
