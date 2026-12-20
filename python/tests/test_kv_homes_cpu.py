"""The K split of a multi-GPU decode (PC_KV_HOMES, impl.kv_homes): which device keeps each cache state, and the q.K^T
scores summed per device on the numpy fake are the scores of the one sum."""
import dataclasses

import numpy as np
import pytest

from perseus._paths import PKG
from perseus.impl import attention, config, fake, kv_homes, layout
from perseus.impl.ops import FheOps
from perseus.impl.rt import Rt

SINK = PKG / "configs/model/approximation/gpt2_base_n32_ctx512s/configs.json"
HOME = kv_homes.k_bucket_home


@pytest.mark.parametrize("env,want", [(None, ()), ("0", ()), ("off", ()), ("0,1", (0, 1)), (" 0, 1,2 ", (0, 1, 2))])
def test_devices(env, want, monkeypatch):
    if env is None:
        monkeypatch.delenv("PC_KV_HOMES", raising=False)
    else:
        monkeypatch.setenv("PC_KV_HOMES", env)
    assert kv_homes.devices() == want


def test_runs_of_buckets_dealt_round_robin():
    run = kv_homes.RUN
    assert [kv_homes.k_bucket_home(c, (0, 1)) for c in range(5 * run // 2)] == [0] * run + [1] * run + [0] * (run // 2)
    assert {kv_homes.k_bucket_home(c, ()) for c in range(3 * run)} == {0}
    keys = [f"{kv_homes.K_BUCKET}{run}", f"{kv_homes.K_BUCKET}0", "kp.0", "vb.9", "kref"]
    assert [kv_homes.state_home(k, (0, 1)) for k in keys] == [1, 0, 0, 0, 0]
    assert [kv_homes.state_home(k, ()) for k in keys] == [0] * len(keys)


def _scores(monkeypatch, kc, homes):
    """q.K^T of kc random keys on the fake with PC_KV_HOMES=`homes` (runs of one bucket) and the devices its buckets
    were summed on."""
    monkeypatch.setenv("PC_KV_HOMES", homes)
    monkeypatch.setattr(kv_homes, "RUN", 1)
    seen = set()
    monkeypatch.setattr(kv_homes, "k_bucket_home", lambda c, h: seen.add(HOME(c, h)) or HOME(c, h))
    fhe, inf = fake.make_fake(complex_payload=True)
    rt = Rt(FheOps(inf, fake.core, fhe.unit), layout.Dims.from_inf(inf))
    for k in ("sm_den_recip", "sm_periodic", "sm_periodic_general", "sm_fold", "sm_cheb_gs", "hrs_pack", "kv_lanes"):
        setattr(rt.ops, k, True)
    d = rt.dims
    cfg = dataclasses.replace(config.load_configs(str(SINK)).softmax["transformer.h.3.attn"], key_lanes=0, pair_heads=0)
    rng = np.random.default_rng(7)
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
    return scores.vec, seen


@pytest.mark.parametrize("kc", [130, 200])
def test_split_scores_are_the_scores(monkeypatch, kc):
    want, one = _scores(monkeypatch, kc, "0")
    got, split = _scores(monkeypatch, kc, "0,1")
    assert one == {0} and split == {0, 1}
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-12 * np.abs(want).max())
    assert np.abs(want).max() > 1e-3
