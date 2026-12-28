"""KV_V_FOLD (attention.caches.v_fold): the V buckets summed over the score period as they are written. On the numpy fake: the
stored sums are the sums of the unfolded buckets, P.V gives the unfolded value at every cache length up to the 512th key
with half the selector products and no sum left to the read at the full period; the prefill hand-off builds the same
sums; the encoder gives a summed selector the exact words of its parts' sum."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from perseus.decoder.prefix import PlainOps, expanded_heads  # noqa: E402
from perseus.impl import attention, fake, layout  # noqa: E402
from perseus.impl.attention.push import _v_items  # noqa: E402
from perseus.impl.handoff import to_decode_cache  # noqa: E402
from perseus.impl.layout import Dims, encode_linear_input  # noqa: E402
from perseus.impl.ops import FheOps  # noqa: E402
from perseus.impl.rt import Rt  # noqa: E402
from test_handoff_cpu import _bases  # noqa: E402

GEOM = dict(N=8192, hid=1024, dim=1024, H=8, H_real=8, E=1024, E_real=1024)      # t 8, tH 64, 128 feature blocks
LLAMA = Dims(32768, 4096, 4096, 32, 32, 16384, 14336)


class Counting(FheOps):
    """The masks, sums and products the push and P.V issue."""
    n = None

    def _hit(self, k, m=1):
        if self.n is not None:
            self.n[k] = self.n.get(k, 0) + m

    def mult_pt_many(self, ct, vecs, tags, **kw):
        self._hit("mask", len(vecs))
        return super().mult_pt_many(ct, vecs, tags, **kw)

    def inplace_add(self, a, b):
        self._hit("add")
        return super().inplace_add(a, b)


def _run(fold, monkeypatch, kcs, kv_lanes=True, lanes=0, geom=GEOM, pair=False):
    monkeypatch.setenv("KV_V_FOLD", str(fold))
    fhe, inf = fake.make_fake(complex_payload=True, **geom)
    rt = Rt(Counting(inf, fake.core, fhe.unit), layout.Dims.from_inf(inf))
    ops, d = rt.ops, rt.dims
    ops.sm_periodic = ops.sm_periodic_general = True
    ops.kv_lanes = kv_lanes
    rng = np.random.default_rng(11)
    kv, out = attention.ComplexKVCache(d.d_head, fold=attention.v_fold(d)), {}
    for n in range(1, max(kcs) + 1):
        k, v = rng.standard_normal(d.hid), rng.standard_normal(d.hid)
        ops.n = {}
        attention.cache_kv_push_packed_complex(rt, kv, fake.FakeCt(np.repeat(k, d.t) + 1j * np.repeat(v, d.t), 34))
        push, ops.n = ops.n, {}
        if n in kcs:
            # scores of the period: group g's lanes in every block b with b % Gp == g
            per = attention.sm_periodic(rt, n)
            p = np.random.default_rng(n).random((per, d.tH)) * (np.arange(per * d.t).reshape(per, 1, d.t) < n).repeat(d.H, 1).reshape(per, d.tH)
            res = attention.complex_softmax_v(rt, kv, fake.FakeCt(np.tile(p.ravel(), d.N // (per * d.tH)), 34), lanes, pair)
            out[n] = dict(pv=res.vec, meta=(res.level, res.noise_deg), v=[b.vec.copy() for b in kv.v_buckets], push=push,
                          state=(kv.v_buckets[0].level, kv.v_buckets[0].noise_deg), read=ops.n, keys=len(kv.cts("x.")[1]))
    return out


# every period 1 .. 64, both sides of each step, and the last key of 512
KCS = (1, 7, 8, 9, 16, 17, 32, 33, 64, 65, 128, 129, 256, 257, 300, 505, 511, 512)


@pytest.mark.parametrize("kv_lanes", [True, False])
def test_same_values_at_every_period(monkeypatch, kv_lanes):
    want, got = _run(0, monkeypatch, KCS, kv_lanes), _run(64, monkeypatch, KCS, kv_lanes)
    for n in KCS:
        a, b = want[n], got[n]
        assert (len(a["v"]), len(b["v"])) == (64, 32)
        for j in range(32):
            np.testing.assert_array_equal(b["v"][j], a["v"][j] + a["v"][j + 32], err_msg=f"{n} keys, bucket {j}")
        np.testing.assert_allclose(b["pv"], a["pv"], rtol=0, atol=1e-12 * max(1.0, np.abs(a["pv"]).max()), err_msg=str(n))
        assert a["meta"] == b["meta"] and a["state"] == b["state"]
        assert b["push"]["mask"] == a["push"]["mask"] - 32 == 32
        assert a["read"].get("add", 0) - b["read"].get("add", 0) == 32


def test_the_full_period_reads_without_a_sum(monkeypatch):
    got = _run(64, monkeypatch, (512,))[512]
    assert got["read"].get("add", 0) == 0


@pytest.mark.parametrize("fold", [16, 32])
def test_narrower_folds(monkeypatch, fold):
    """A shorter context may fold further; past its period the push refuses."""
    last = fold * 8
    kcs = tuple(k for k in KCS if k <= last)
    want, got = _run(0, monkeypatch, kcs), _run(fold, monkeypatch, kcs)
    for n in kcs:
        np.testing.assert_allclose(got[n]["pv"], want[n]["pv"], rtol=0, atol=1e-12 * max(1.0, np.abs(want[n]["pv"]).max()))
    with pytest.raises(ValueError, match="holds"):
        _run(fold, monkeypatch, (last + 1,))


def test_the_513th_key_is_refused(monkeypatch):
    with pytest.raises(ValueError, match="holds 512 keys"):
        _run(64, monkeypatch, (513,))


def test_the_read_refuses_other_periods(monkeypatch):
    monkeypatch.setenv("KV_V_FOLD", "64")
    fhe, inf = fake.make_fake(complex_payload=True, **GEOM)
    rt = Rt(FheOps(inf, fake.core, fhe.unit), layout.Dims.from_inf(inf))
    kv = attention.ComplexKVCache(rt.dims.d_head, fold=attention.v_fold(rt.dims))
    kv.k_count, rt.ops.sm_periodic = 5, False
    with pytest.raises(ValueError, match="SM_PERIODIC"):      # SM_PERIODIC off: every pair wants its own rotation
        attention.complex_softmax_v(rt, kv, None)


def test_switch(monkeypatch):
    monkeypatch.delenv("KV_V_FOLD", raising=False)
    assert attention.v_fold(LLAMA) == 0
    for v, want in (("0", 0), ("64", 64), ("128", 0)):
        monkeypatch.setenv("KV_V_FOLD", v)
        assert attention.v_fold(LLAMA) == want
    for v in ("3", "256", "1"):
        monkeypatch.setenv("KV_V_FOLD", v)
        with pytest.raises(ValueError):
            attention.v_fold(LLAMA)


def test_step_masks_list_the_pushs_selectors(monkeypatch):
    """The masks encoded ahead of a token are the ones its push uses."""
    monkeypatch.setenv("KV_V_FOLD", "64")
    ops = PlainOps()
    ops.kv_lanes = True
    seen = []
    rt = Rt(ops, LLAMA)
    monkeypatch.setattr(rt, "mult_masks", lambda ct, keys, builds: (seen.extend(keys), [ct * 0 for _ in keys])[1])
    kv = attention.ComplexKVCache(128, fold=64)
    attention.cache_kv_push_packed_complex(rt, kv, np.zeros(LLAMA.N, complex))
    assert seen == [k for k, _ in _v_items(LLAMA, 0, 0, True, 64)]
    assert len(seen) == len(set(seen)) == 32


def test_step_masks_follow_the_caches_fold(monkeypatch):
    """The step's V selectors are those of the cache's own fold (the model passes kv.v_fold), whatever the switch says by
    then; without a cache's they follow the switch."""
    import dataclasses

    from perseus._paths import PKG
    from perseus.impl import config
    cfg = config.load_configs(str(PKG / "configs/model/approximation/gpt2_base_n32_kc16r_cm/configs.json")).softmax["transformer.h.0.attn"]
    cfg = dataclasses.replace(cfg, ref_keys=(), ref_window=0)
    fhe, inf = fake.make_fake(complex_payload=True, **GEOM)
    rt = Rt(FheOps(inf, fake.core, fhe.unit), layout.Dims.from_inf(inf))
    rt.ops.sm_periodic = rt.ops.sm_periodic_general = rt.ops.kv_lanes = True
    d, kc = rt.dims, 10                                     # the push of key 9: group 1, lane 1
    for env, fold in (("0", 64), ("64", 0), ("64", None), ("0", None)):
        monkeypatch.setenv("KV_V_FOLD", env)
        got = [k for k, _ in attention.complex_attention_step_masks(rt, cfg, kc, (kc - 1) % d.t, fold=fold)]
        f = int(env) if fold is None else fold
        want = [k for k, _ in _v_items(d, (kc - 1) // d.t, (kc - 1) % d.t, True, f)]
        assert len(want) == (32 if f else 64) and got[-len(want):] == want, (env, fold)


@pytest.mark.parametrize("T,paged", [(1, False), (8, False), (63, False), (65, False), (127, False), (200, True), (255, True), (511, True)])
@pytest.mark.parametrize("refresh", [False, True])
def test_the_handed_cache_is_the_pushed_one(T, paged, refresh, monkeypatch):
    d, (H, HKV, DH) = LLAMA, (32, 8, 128)
    rng = np.random.default_rng(T)
    Vf = rng.standard_normal((T + 1, HKV, DH))
    lin = lambda f: encode_linear_input(f, d.N, d.hid, d.hid)
    bases = _bases(T, paged)

    def src(b, c):
        x = np.zeros(d.N)
        for lane in range(64):
            p = bases[c] + lane
            if p > T or (c + 1 < len(bases) and p >= bases[c + 1]):
                break
            for m in range(4):
                x[np.arange(DH) * 256 + 64 * m + lane] = Vf[p, 4 * b + m]
        return x
    V = [[src(b, c) for c in range(len(bases))] for b in range(2)]
    bos = np.zeros(d.N)
    bos[np.arange(d.hid) * d.t] = expanded_heads(Vf[0].ravel(), H, HKV, DH)
    monkeypatch.setenv("KV_V_FOLD", "64")
    ops = PlainOps()
    ops.kv_lanes = True
    ref = attention.ComplexKVCache(DH, fold=64)
    for p in range(T + 1):
        v = expanded_heads(Vf[p].ravel(), H, HKV, DH)
        cache_in = 1j * lin(v)
        attention.cache_kv_push_packed_complex(Rt(ops, d), ref, cache_in)
    got = to_decode_cache(Rt(PlainOps(), d), V, V, T, bos, bos, bases=bases if paged else None, refresh=(lambda c: c) if refresh else None)
    assert got.v_fold == 64 and len(got.v_buckets) == 32
    for a, b in zip(got.v_buckets, ref.v_buckets):
        assert np.allclose(a, b, atol=1e-9)


def _encode(z, scale):
    """The coefficients FFTSpecialInv (pc-core encode.rs) and the rounding give the slot vector z, stage by stage."""
    n = len(z)
    five = np.ones(n, dtype=np.int64)
    for i in range(1, n):
        five[i] = five[i - 1] * 5 % (4 * n)
    z, h = z.astype(np.complex128), n // 2
    while h:
        lenq = 8 * h
        w = np.exp(2j * np.pi * ((lenq - five[:h] % lenq) % lenq) / lenq)
        b = z.reshape(-1, 2 * h)
        z = np.concatenate([b[:, :h] + b[:, h:], (b[:, :h] - b[:, h:]) * w], axis=1).ravel()
        h //= 2
    c = np.concatenate([z.real, z.imag]) / n * scale
    return (np.sign(c) * np.floor(np.abs(c) + 0.5)).astype(np.int64)       # round half away from zero, as llround


@pytest.mark.parametrize("P", [64, 32])
def test_the_summed_selector_encodes_to_the_sum(P):
    d, F, scale = LLAMA, 128 // P, 2.0 ** 56
    for c, rr in ((0, 0), (63, 7), (37, 3)):
        c %= P
        one, two = _v_items(d, c, rr, True, 0), _v_items(d, c, rr, True, P)
        for p in (0, 5, P // 2 - 1):
            parts = sum(_encode(one[p + f * P // 2][1](), scale) for f in range(F))
            np.testing.assert_array_equal(F * _encode(two[p][1](), scale), parts)


@pytest.mark.parametrize("lanes", [2, 4])
def test_the_key_window_path(monkeypatch, lanes):
    """A key window (SoftmaxCfg.key_lanes: the narrowed one-group P.V while every key fits it) sums every bucket: the
    folded ones give the same value with 31 sums instead of 63."""
    kcs = tuple(k for k in (1, 2, 3, 4) if k <= lanes)
    want, got = _run(0, monkeypatch, kcs, lanes=lanes), _run(64, monkeypatch, kcs, lanes=lanes)
    for n in kcs:
        np.testing.assert_allclose(got[n]["pv"], want[n]["pv"], rtol=0, atol=1e-12 * max(1.0, np.abs(want[n]["pv"]).max()))
        assert (want[n]["read"].get("add", 0), got[n]["read"].get("add", 0)) == (63, 31)


# the same head width with the model's heads in half the head slots (SM_HEAD_PACK's condition)
GEOM_HP = dict(GEOM, dim=512, H_real=4)
KCS_HP = (1, 8, 9, 16, 17, 33, 64, 65, 129, 257, 512, 513, 1000, 1024)


def test_head_pack(monkeypatch):
    """SM_HEAD_PACK: a bucket index walks the packed groups (two groups each), so the fold's period is reached at twice
    the keys: the same sums and P.V up to key 1024, and key 1025 refused."""
    monkeypatch.setenv("SM_HEAD_PACK", "1")
    want, got = _run(0, monkeypatch, KCS_HP, geom=GEOM_HP), _run(64, monkeypatch, KCS_HP, geom=GEOM_HP)
    for n in KCS_HP:
        a, b = want[n], got[n]
        for j in range(32):
            np.testing.assert_array_equal(b["v"][j], a["v"][j] + a["v"][j + 32], err_msg=f"{n} keys, bucket {j}")
        np.testing.assert_allclose(b["pv"], a["pv"], rtol=0, atol=1e-12 * max(1.0, np.abs(a["pv"]).max()), err_msg=str(n))
        assert np.abs(a["pv"]).max() > 1e-3 and a["meta"] == b["meta"] and a["state"] == b["state"]
        assert b["push"]["mask"] == a["push"]["mask"] - 32 == 32
    assert got[1024]["read"].get("add", 0) == 0          # the full period reads without a class sum
    with pytest.raises(ValueError, match="holds 1024 keys"):
        _run(64, monkeypatch, (1025,), geom=GEOM_HP)


def test_paired_heads(monkeypatch):
    """pair_heads (two heads a lane block, at most t / 2 keys): its P.V reads the sum of every bucket, the same sum folded
    or not."""
    kcs = (1, 2, 3, 4)
    want, got = _run(0, monkeypatch, kcs, lanes=4, pair=True), _run(64, monkeypatch, kcs, lanes=4, pair=True)
    for n in kcs:
        np.testing.assert_allclose(got[n]["pv"], want[n]["pv"], rtol=0, atol=1e-12 * max(1.0, np.abs(want[n]["pv"]).max()))
        assert np.abs(want[n]["pv"]).max() > 1e-3 and want[n]["meta"] == got[n]["meta"]


def test_two_gpu_homes(monkeypatch):
    """PC_KV_HOMES deals the complete K buckets over the devices and nothing else: every summed V bucket stays on device 0,
    and the pushes and P.V are the one-device ones."""
    from perseus.impl import kv_homes
    kcs = (9, 65, 300, 512)
    one = _run(64, monkeypatch, kcs)
    monkeypatch.setenv("PC_KV_HOMES", "0,1")
    two, off = _run(64, monkeypatch, kcs), _run(0, monkeypatch, kcs)
    homes = kv_homes.devices()
    assert homes == (0, 1)
    for n in kcs:
        np.testing.assert_array_equal(two[n]["pv"], one[n]["pv"])
        np.testing.assert_allclose(two[n]["pv"], off[n]["pv"], rtol=0, atol=1e-12 * max(1.0, np.abs(off[n]["pv"]).max()))
        assert two[n]["keys"] == off[n]["keys"] - 32
    assert [kv_homes.state_home(f"vb.{j}", homes) for j in range(32)] == [0] * 32


def test_past_the_period_no_read_exists():
    """Why key P t + 1 is refused and not served: groups c and c + P put feature block f in the same bucket, at the same
    slots, so two caches that differ only by moving a value between them hold the same sums, while the scores of 2 P
    groups weigh the two groups apart: no function of the summed buckets gives both outputs."""
    d, P = LLAMA, 64
    for c, p in ((0, 0), (5, 17), (63, 31)):
        a = [k for k, _ in _v_items(d, c, 3, True, P)][p]
        b = [k for k, _ in _v_items(d, c + P, 3, True, P)][p]
        assert a == b                                    # one selector for both groups: the same slots of the same bucket
        one = [k for k, _ in _v_items(d, c, 3, True, 0)]
        two = [k for k, _ in _v_items(d, c + P, 3, True, 0)]
        assert one[p] != two[p] and one[p] == two[p + P // 2]     # unfolded they sit in buckets P / 2 apart


@pytest.mark.parametrize("v_level", [0, 42])
def test_vfold_capture_records_pending_rescale(monkeypatch, v_level):
    """The first doubling must consume the level its producer actually emits."""
    from perseus.config import plan_runtime
    from perseus.impl import fakecap

    plan = Path(__file__).resolve().parents[2] / "bootstrap_placements/llama31_8b_decode_ctx512_w512_kdiag_norm14_argmax"
    monkeypatch.setenv("SM_KDIAG", "0")
    monkeypatch.setenv("KV_V_FOLD", "64")
    _, inf = fakecap.make_session(LLAMA, set(range(-8, 9)), config=plan_runtime(str(plan)))
    rt = Rt(FheOps(inf, fakecap.core, 2), LLAMA)
    rt.ops.kv_lanes = rt.ops.sm_periodic = rt.ops.sm_periodic_general = True
    kv = attention.ComplexKVCache(LLAMA.d_head, fold=64)
    kv.v_level = v_level
    inf.fhe.nodes = []
    x = rt.ops.level_drop(rt.ops.encode_token(np.zeros(LLAMA.dim)), 24)
    attention.cache_kv_push_packed_complex(rt, kv, x)

    producers = {node["output"]: node for node in inf.fhe.nodes}
    fold = [node for node in inf.fhe.nodes if "vfold" in node.get("step", "")]
    double = fold[-1]
    assert double["inputs"][0] == double["inputs"][1]
    src = producers[double["inputs"][0]]
    assert src["output_level"] == double["input_levels"][0]
    assert src["output_noise_level"] == 1
    assert len(fold) == (1 if v_level else 2)
