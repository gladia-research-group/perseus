"""LLAMA_GATEUP_STACK (decoder/weights.gateup_stack): gate and up / c as one hid -> 2E linear, one ciphertext, one refresh.
On the numpy fake: the late unpack equals the cascade, the stacked output holds today's gate and up slot for slot, and a whole
block's output and caches equal today's; off, the entries and the block are today's."""
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from perseus._paths import PKG  # noqa: E402
from perseus.decoder import weights as W  # noqa: E402
from perseus.decoder.block import llama_block  # noqa: E402
from perseus.decoder.config import load_configs  # noqa: E402
from perseus.decoder.env import rot_steps  # noqa: E402
from perseus.impl import attention, fake, layout  # noqa: E402
from perseus.impl.linear import (EncodedLinear, apply_linear_outputpack, apply_linear_outputpack_late,  # noqa: E402
                                 linear, prepare_linear_input)
from perseus.impl.ops import FheOps  # noqa: E402
from perseus.impl.rt import Rt  # noqa: E402

CFG = PKG / "configs/model/approximation/llama31_8b_n32_ctx512_norm14/configs.json"
DIMS = dict(N=1024, hid=128, dim=128, H=4, H_real=4, E=512, E_real=448)      # Llama's shape at N / 32: t = 8, tp_E = 2


def _rt(monkeypatch, **env):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    d = layout.Dims(**DIMS)
    fhe, inf = fake.make_fake(complex_payload=True, **DIMS, rot_steps=set(rot_steps(d)))
    ops = FheOps(inf, fake.core, fhe.unit)
    for k in ("ln_cheb", "gelu_fold", "kv_lanes", "qkv_lanes", "sm_den_recip", "sm_periodic", "sm_periodic_general", "sm_fold",
              "sm_cheb_gs", "hrs_pack", "cheb_bsgs", "rms_affine_fold", "neg_free", "pv_beside"):
        setattr(ops, k, True)
    fhe._limit = 1 << 30
    return Rt(ops, d), d


def _mats(rng, d, act):
    real = np.arange(d.E) < d.E_real
    return (rng.standard_normal((d.hid, d.E)) * real * 0.05 / act.xmax, rng.standard_normal((d.hid, d.E)) * real * 0.05,
            rng.standard_normal((d.E, d.hid)) * real[:, None] * 0.05)


def _stacked(G, U, c, d):
    return EncodedLinear.encode(W.stacked_gate_up(G, U, c, d.N, d.hid, d.E), d.N, d.hid, 2 * d.E, outputpack=True)


@pytest.mark.parametrize("d_in, d_out", [(128, 512), (128, 1024), (512, 128)])
def test_late_unpack_is_the_cascade(monkeypatch, d_in, d_out):
    rt, d = _rt(monkeypatch)
    rng = np.random.default_rng(1)
    w = EncodedLinear.encode(rng.standard_normal((d_in, d_out)), d.N, d_in, d_out, outputpack=True)
    x = prepare_linear_input(rt, rt.ops.encode_token(rng.standard_normal(d.dim)), d_in, d_out)
    p = layout.cm_params(d.N, d_in, d_out)
    rt.ops.fhe._rot = set(range(-d.N, d.N))      # the shift by t tp alone is a key of the 2E = N shape only
    want, got = (rt.ops.decrypt_slots(f(rt, x, w)) for f in (apply_linear_outputpack, apply_linear_outputpack_late))
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-11 * np.abs(want).max(), err_msg=str(p))


@pytest.mark.parametrize("c", [3.7, -1.9])
def test_stacked_slots(monkeypatch, c):
    """Slot 2m is today's gate, slot 2m + 1 today's up / c, with the keys the model has; padded features are zero."""
    rt, d = _rt(monkeypatch)
    act = load_configs(str(CFG)).block(10)[3]
    rng = np.random.default_rng(2)
    G, U, _ = _mats(rng, d, act)
    x = rt.ops.encode_token(rng.standard_normal(d.dim))
    g, u = (np.real(rt.ops.decrypt_slots(linear(rt, x, EncodedLinear.encode(M, d.N, d.hid, d.E, outputpack=True))))[::2]
            for M in (G, U))
    w = _stacked(G, U, c, d)
    z = np.asarray(rt.ops.decrypt_slots(apply_linear_outputpack_late(rt, prepare_linear_input(rt, x, d.hid, 2 * d.E), w)))
    assert np.abs(np.imag(z)).max() < 1e-12
    np.testing.assert_allclose(np.real(z)[::2], g, rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.real(z)[1::2] * c, u, rtol=0, atol=1e-12)
    assert (layout.active_expanded_mask(d, 1.0)[1::2] == 0).all() and (g == 0).sum() == d.E - d.E_real
    assert w.pts.shape[0] == 2 * EncodedLinear.encode(G, d.N, d.hid, d.E, outputpack=True).pts.shape[0]     # today's rows


@pytest.mark.parametrize("b", [0, 10, 25, 31])       # SiLU degrees 14, 28, 60, 252
@pytest.mark.parametrize("last", [False, True])
def test_block_equals_todays(monkeypatch, b, last):
    monkeypatch.setenv("SM_KDIAG", "0")
    cfgs = load_configs(str(CFG))
    ln1, ln2, sm, act = cfgs.block(b)
    rng = np.random.default_rng(7)
    out = []
    d = layout.Dims(**DIMS)
    H, dh, kc = d.H, d.d_head, 2
    sm = dataclasses.replace(sm, key_lanes=0, pair_heads=0, shift_vec=tuple(rng.standard_normal(H * dh) * 0.05),
                             shift_quad=tuple(rng.standard_normal(H * (dh // 2)) * 0.005),
                             shift_bias=tuple(sm.shift_bias[:H]), shift_lnkc=tuple(sm.shift_lnkc[:H]))
    rope = attention.Rope(cfgs.model["rope_inv_freq"][:dh // 2])
    hid = (d.hid, d.hid)
    Q, K, V, O = (rng.standard_normal(hid) * s for s in (0.05, 0.05, 0.05, 0.01))
    G, U, D = _mats(rng, d, act)
    enc = lambda M, op=False: EncodedLinear.encode(M, d.N, *M.shape, outputpack=op)
    x = rng.standard_normal(d.hid)
    x *= np.sqrt(0.5 * (ln1.cheb_lo + ln1.cheb_hi) / ln1.c_eff_sq(kc) / np.mean(x * x))
    ks, vs = ([rng.standard_normal(d.hid) * 0.3 for _ in range(kc)] for _ in range(2))
    c = 1.3 * np.abs(U).sum(0).max()
    for stack in (False, True):
        rt, d = _rt(monkeypatch)
        w = W.BlockWeights(q=enc(Q), k=None, v=None, out=enc(O), kv=enc(K + 1j * V), tag=f"b{b}.", down=enc(D, True),
                           gate=None if stack else enc(G, True), up=None if stack else enc(U, True),
                           gateup=_stacked(G, U, c, d) if stack else None, gateup_c=c if stack else 0.0)
        from perseus.decoder.prefix import plain_cache_n
        shift = (f"b{b}", attention.shift_slots(d, sm))
        pk = plain_cache_n(d, ks, vs, "cachemir_complex", rope, centre=False, shift=shift)
        kv = attention.ComplexKVCache(dh, centre=False, shift=shift)
        ct = lambda v: None if v is None else fake.FakeCt(np.array(v), 24)
        kv.k_buckets, kv.k_pend, kv.v_buckets = ([ct(v) for v in vs_] for vs_ in (pk.k_buckets, pk.k_pend, pk.v_buckets))
        kv.k_count, kv.v_count = pk.k_count, pk.v_count
        rt.tap = None
        y = llama_block(rt, rt.ops.encode_token(x), w, kv, (ln1, ln2, sm, act), kc, rope, last=last)
        out.append(np.asarray(rt.ops.decrypt_slots(y)))
    assert np.abs(out[0]).max() > 1e-2
    np.testing.assert_allclose(out[1], out[0], rtol=0, atol=1e-9 * np.abs(out[0]).max())


def test_switch(monkeypatch, tmp_path):
    """Off (the default) nothing reads the scales; on, they come from gateup_c.json next to the configs."""
    d = layout.Dims(32768, 4096, 4096, 32, 32, 16384, 14336)
    monkeypatch.delenv("LLAMA_GATEUP_STACK", raising=False)
    act = load_configs(str(CFG)).block(3)[3]
    assert W.gateup_stack(d, act) == 0.0
    monkeypatch.setenv("LLAMA_GATEUP_STACK", "1")
    with pytest.raises(ValueError, match="gateup_c.json"):
        W.gateup_stack(d, dataclasses.replace(act, stack_c=None))
    assert W.gateup_stack(d, dataclasses.replace(act, stack_c=0.0)) == 0.0      # this layer keeps two linears
    (tmp_path / "configs.json").write_bytes(CFG.read_bytes())
    (tmp_path / "gateup_c.json").write_text(json.dumps({"stack_c": [2.0 + b for b in range(32)]}))
    assert W.gateup_stack(d, load_configs(str(tmp_path / "configs.json")).block(3)[3]) == 5.0
    with pytest.raises(ValueError, match="2E = N"):
        W.gateup_stack(dataclasses.replace(d, E=8192), dataclasses.replace(act, stack_c=1.0))
