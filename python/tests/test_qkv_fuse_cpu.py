"""LLAMA_QKV_FUSE (one complex linear Q + i (K, V)) and LLAMA_OUT_FOLD (the out projection on x + i rot(x, N/2)), slot by slot
against the unfused path on the CPU: random and impulse inputs over every head boundary, the levels, and a clean imaginary
axis where the K / V push refreshes on the real route."""
import dataclasses

import numpy as np
import pytest

from perseus.decoder import env as E
from perseus.decoder import weights as W
from perseus.impl import fake, layout
from perseus.impl.attention import ComplexKVCache
from perseus.impl.attention.push import QAxis, kv_push
from perseus.impl.layout import Dims
from perseus.impl.linear import EncodedLinear, linear, linear_multi, linear_sum
from perseus.impl.ops import FheOps
from perseus.impl.rt import Rt

SMALL = Dims(2048, 256, 256, 16, 16, 512, 512)          # t = 8, 16 heads of 16
LLAMA = Dims(32768, 4096, 4096, 32, 32, 16384, 14336)


def session(monkeypatch, d, G=0, fold=0):
    for k, v in dict(KV_LANES=1, QKV_LANES=1, CKKS_COMPLEX=1, LLAMA_QKV_FUSE=G, LLAMA_OUT_FOLD=fold,
                     LADDER_RADIX_BITS=3).items():
        monkeypatch.setenv(k, str(v))
    fhe, inf = fake.make_fake(N=d.N, hid=d.hid, dim=d.dim, H=d.H, H_real=d.H_real, E=d.E, E_real=d.E_real,
                              complex_payload=True, limit=50, strict=True, rot_steps=E.rot_steps(d))
    rt = Rt(FheOps(inf, fake.core, fhe.unit), d)
    assert rt.ops.kv_lanes and rt.ops.qkv_lanes
    return rt, fhe


def matrices(d, H_kv, seed=0):
    """(Q, K, V expanded) with the columns of block_matrices, and the raw ones."""
    rng = np.random.default_rng(seed)
    q = rng.standard_normal((d.hid, d.hid)) / 16
    k, v = (rng.standard_normal((d.hid, H_kv * d.d_head)) / 16 for _ in range(2))
    ex = lambda M: W.expand_kv(M, d.H, H_kv, d.d_head)
    return [layout.rearrange_qkv_weights(M, d.H) for M in (q, ex(k), ex(v))]


def inputs(d, H_kv):
    """A random input, then impulses on both sides of head, group and half-vector boundaries."""
    yield np.random.default_rng(1).standard_normal(d.hid)
    for f in sorted({0, 1, d.H - 1, d.H, d.hid // 2 - 1, d.hid // 2, d.hid - d.H, d.hid - 1}):
        yield 4.0 * (np.arange(d.hid) == f)


def enc(d, x, level=36):
    return fake.FakeCt(layout.encode_linear_input(x, d.N, d.hid, d.hid), level)


# ── the folded linear ──
@pytest.mark.parametrize("d,bstep", [(SMALL, 0), (SMALL, 2), (SMALL, 8), (LLAMA, 0), (LLAMA, 32)])
def test_folded_linear_is_the_linear(monkeypatch, d, bstep):
    rt, fhe = session(monkeypatch, d, fold=bstep or 1)
    M = np.random.default_rng(3).standard_normal((d.hid, d.hid))
    a, b = EncodedLinear.encode(M, d.N, d.hid, d.hid), EncodedLinear.encode_folded(M, d.N, d.hid, d.hid, bstep)
    assert 2 * len(b.pts) == len(a.pts)
    for x in list(inputs(d, 1))[: None if d is SMALL else 4]:
        ya, yb = linear(rt, enc(d, x), a), linear(rt, enc(d, x), b)
        np.testing.assert_allclose(yb.vec, ya.vec, atol=1e-11 * np.abs(ya.vec).max())     # every slot, both axes
        assert (yb.level, yb.noise_deg) == (ya.level, ya.noise_deg)


def test_folded_input_is_rescaled_first(monkeypatch):
    """The rotation by N/2 runs on the rescaled input (degree 1), and no baby step is left to rescale."""
    d = SMALL
    rt, fhe = session(monkeypatch, d, fold=1)
    b = EncodedLinear.encode_folded(np.eye(d.hid), d.N, d.hid, d.hid)
    seen, old = [], rt.ops.rotate
    rt.ops.rotate = lambda a, k: (seen.append((k, a.level, a.noise_deg)), old(a, k))[1]
    x = fake.FakeCt(layout.encode_linear_input(np.ones(d.hid), d.N, d.hid, d.hid), 36, 2)
    linear(rt, x, b)
    assert (d.N // 2, x.level + 2, 1) in seen, seen


def test_folded_input_leakage(monkeypatch):
    """An imaginary error of the input lands on the folded output at the size a real one has there, not amplified."""
    d = SMALL
    rt, _ = session(monkeypatch, d, fold=1)
    rng = np.random.default_rng(4)
    M = rng.standard_normal((d.hid, d.hid))
    b = EncodedLinear.encode_folded(M, d.N, d.hid, d.hid)
    x, e = rng.standard_normal(d.hid), 1e-6 * rng.standard_normal(d.hid)
    v = layout.encode_linear_input(x, d.N, d.hid, d.hid)
    ev = layout.encode_linear_input(e, d.N, d.hid, d.hid)
    run = lambda s: linear(rt, fake.FakeCt(s, 36), b).vec
    base = run(v)
    im, re = np.std(run(v + 1j * ev) - base), np.std(run(v + ev) - base)
    assert 0 < im < 1.5 * re
    assert np.abs(run(v + 1j * ev).imag).max() == 0.0


def test_folded_linear_is_not_shared(monkeypatch):
    d = SMALL
    rt, _ = session(monkeypatch, d, fold=1)
    b = EncodedLinear.encode_folded(np.eye(d.hid), d.N, d.hid, d.hid)
    for f in (lambda: linear_multi(rt, enc(d, np.ones(d.hid)), [b, b]), lambda: linear_sum(rt, [enc(d, np.ones(d.hid))], [b])):
        with pytest.raises(ValueError):
            f()


# ── Q + i (K, V) ──
@pytest.mark.parametrize("d,H_kv", [(SMALL, 8), (SMALL, 4), (SMALL, 2), (SMALL, 1), (LLAMA, 8)])
def test_fused_push_is_the_push(monkeypatch, d, H_kv):
    G = d.H // H_kv
    rt, fhe = session(monkeypatch, d, G=G)
    Q, K, V = matrices(d, H_kv)
    e = lambda M: EncodedLinear.encode(M, d.N, d.hid, d.hid)
    wq, wkv, wf = e(Q), e(K + 1j * V), e(W.fuse_qkv(Q, K, V, d.H, G))
    seen, real = [], type(rt.ops).bootstrap_real

    def spy(ops, x):
        seen.append((x.vec.copy(), x.level, x.noise_deg))
        return real(ops, x)
    monkeypatch.setattr(type(rt.ops), "bootstrap_real", spy)
    one, two = ComplexKVCache(d.d_head), ComplexKVCache(d.d_head)
    for x in list(inputs(d, H_kv))[: None if d is SMALL else 3]:
        P, q = linear_multi(rt, enc(d, x), [wkv, wq])
        fhe.calls.clear()
        qa = kv_push(rt, one, P, q)
        ca = list(fhe.calls)
        F = linear(rt, enc(d, x), wf)
        assert (F.level, F.noise_deg) == (P.level, P.noise_deg)
        fhe.calls.clear()
        qb = kv_push(rt, two, F, QAxis(G))
        cb = list(fhe.calls)
        (sa, la, na), (sb, lb, nb) = seen[-2:]
        assert (la, na) == (lb, nb)                                 # no level more before the refresh
        np.testing.assert_allclose(sb, sa, atol=1e-11)              # the refreshed payload, all N slots
        assert np.abs(np.imag(sb)).max() == 0.0                     # its imaginary axis is empty, not merely small
        # K, V on every query head, Q: against the matrices themselves
        s = np.real(sb).reshape(d.hid, d.t)
        for lane, M in enumerate((K, V, Q)):
            np.testing.assert_allclose(s[:, lane], x @ M, atol=1e-11)
        assert np.abs(s[:, 3:]).max() == 0.0
        np.testing.assert_allclose(qb.vec, qa.vec, atol=1e-11)
        assert (qa.level, qa.noise_deg) == (qb.level, qb.noise_deg)
        n = lambda c, f: sum(y.startswith(f) for y in c)
        assert n(cb, "conjugate") == n(ca, "conjugate") - 1
        assert n(cb, "mult_pt") == n(ca, "mult_pt") - 1
    A, B = (c.k_buckets + c.k_pend + [v for v in c.v_buckets if v is not None] for c in (one, two))
    assert len(A) == len(B)
    for a, b in zip(A, B):
        np.testing.assert_allclose(b.vec, a.vec, atol=1e-11)
        assert (a.level, a.noise_deg) == (b.level, b.noise_deg)


def test_each_kv_column_is_used_once_a_half():
    """Every distinct K and V column sits on the imaginary axis G / 2 times, none is missing, Q is untouched."""
    d, H_kv, G = LLAMA, 8, 4
    k = (np.arange(H_kv * d.d_head) + 1.0)[None, :]          # columns told apart by value
    v = k + 10000
    ex = lambda M: layout.rearrange_qkv_weights(W.expand_kv(M, d.H, H_kv, d.d_head), d.H)
    F = W.fuse_qkv(np.full((1, d.hid), 7.0), ex(k), ex(v), d.H, G)
    assert (F.real == 7).all()
    vals, n = np.unique(F.imag, return_counts=True)
    np.testing.assert_array_equal(vals, np.sort(np.concatenate([k[0], v[0]])))
    assert (n == G // 2).all()


def test_off_by_default_and_refusals(monkeypatch):
    for k in ("LLAMA_QKV_FUSE", "LLAMA_OUT_FOLD"):
        monkeypatch.delenv(k, raising=False)
    base = E.rot_steps(LLAMA)
    assert W.qkv_axis(LLAMA) == 0 and W.out_fold(LLAMA) == 0 and not W.fused_rot_steps(LLAMA)
    monkeypatch.setenv("LLAMA_OUT_FOLD", "1")
    assert W.out_fold(LLAMA) == 16 and E.rot_steps(LLAMA) == base                  # no key more
    monkeypatch.setenv("LLAMA_QKV_FUSE", "4")
    assert E.rot_steps(LLAMA) == base                                              # nor here
    monkeypatch.setenv("LLAMA_OUT_FOLD", "32")
    assert W.out_fold(LLAMA) == 32 and E.rot_steps(LLAMA) == base
    assert [b for b in range(32) if not W.out_fold_at(LLAMA, b, 32)] == [0, 31]    # the first and the last block stay
    monkeypatch.setenv("LLAMA_OUT_FOLD_SKIP", "none")
    assert all(W.out_fold_at(LLAMA, b, 32) == 32 for b in range(32))
    for bad in ("1", "3", "64"):
        monkeypatch.setenv("LLAMA_QKV_FUSE", bad)
        with pytest.raises(ValueError):
            W.qkv_axis(LLAMA)
    monkeypatch.setenv("LLAMA_QKV_FUSE", "4")
    with pytest.raises(ValueError):
        W.qkv_axis(dataclasses.replace(LLAMA, H_real=16))


def test_prefill_refuses_fused_weights():
    """The prefill's dense linears share the decode's weights: a fused block (no Q, or a folded out projection) is refused."""
    from types import SimpleNamespace
    from perseus.impl.prefill.token_linear import dense_linear
    for ws in ([EncodedLinear(64, 64, None), None], [EncodedLinear(64, 64, None, fold=4)]):
        with pytest.raises(ValueError, match="prefill"):
            dense_linear(SimpleNamespace(), [], ws, None, 8, 8)


def test_key_manifest_is_unchanged(monkeypatch):
    """The keys a client is asked for (every role, step and size) are the same with both switches on, stored or packed."""
    from perseus import _pc
    monkeypatch.setenv("PERSEUS_DEVICE", "cpu")
    cfg = _pc.Config.preset("n32_llama_decode")
    cfg.set("chain.preset", "n32sph")
    ask = lambda lay: _pc.Session.key_manifest(cfg, _pc.KeySource.generate(E.rot_steps(LLAMA), conj=True, layout=lay))
    base = [ask(x) for x in ("dense", "packed")]
    monkeypatch.setenv("LLAMA_QKV_FUSE", "4")
    monkeypatch.setenv("LLAMA_OUT_FOLD", "1")
    assert [ask(x) for x in ("dense", "packed")] == base


def test_planner_rescales_a_folded_input(monkeypatch):
    """PLAN_SHARED_FOLD: v of v + i rot(v) is rescaled once before its rotation; off, and for any other sum, it is not."""
    from types import SimpleNamespace as NS

    from perseus.plan.placer.planner import _shared_candidates
    node = lambda op, ins, out: NS(op=op, cipher_inputs=ins, output=out, is_deliberate_bts=False, hint_level=None)

    def graph(mid):
        ns = [node("mult", ["x"], "v"), node("rotate", ["v"], "r"), node(mid, ["r"], "ir"), node("add", ["v", "ir"], "u")]
        return NS(nodes=ns, producer_of={n.output: n for n in ns}, inputs=["x"])

    sim = NS(deg={k: 2 for k in ("v", "r", "ir", "u")})
    monkeypatch.delenv("PLAN_SHARED_FOLD", raising=False)
    assert _shared_candidates(graph("mult_i"), sim, set(), set()) == set()
    monkeypatch.setenv("PLAN_SHARED_FOLD", "1")
    assert _shared_candidates(graph("mult_i"), sim, set(), set()) == {"v"}
    assert _shared_candidates(graph("negate"), sim, set(), set()) == set()
