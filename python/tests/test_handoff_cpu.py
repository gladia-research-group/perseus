"""perseus.impl.handoff on plain slot vectors: the cache re-laid from prefill-layout K / V equals the one the decode
builds by pushing the same positions."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from perseus._paths import PKG  # noqa: E402

from perseus.decoder.prefix import PlainOps, expanded_heads  # noqa: E402
from perseus.impl.attention import ComplexKVCache, Rope, cache_kv_push_packed_complex  # noqa: E402
from perseus.impl.handoff import to_decode_cache  # noqa: E402
from perseus.impl.layout import Dims, encode_linear_input  # noqa: E402
from perseus.impl.rt import Rt  # noqa: E402

CFG = PKG / "configs/model/approximation/llama31_8b_n32/configs.json"
H, HKV, DH = 32, 8, 128


def _rope_float(k, p, inv):
    th = p * np.asarray(inv)
    c, s = np.cos(th), np.sin(th)
    a, b = k[..., :DH // 2], k[..., DH // 2:]
    return np.concatenate([a * c - b * s, b * c + a * s], axis=-1)


def _bases(T, paged):
    """Chunk start positions: 64-token chunks from position 1, or the paged prefill's (page 0 = positions 1..127,
    page p >= 1 = 128 p .. 128 p + 127, two chunks per page)."""
    if not paged:
        return [1 + 64 * c for c in range((T + 63) // 64)]
    out, p = [], 0
    while True:
        b = 1 if p == 0 else 128 * p
        if b > T:
            return out
        out.append(b)
        if b + 64 <= T:
            out.append(b + 64)
        p += 1


@pytest.mark.parametrize("T,paged", [(t, False) for t in (1, 7, 8, 63, 64, 65, 120, 127)]
                         + [(t, True) for t in (128, 191, 200, 255)])
@pytest.mark.parametrize("kv_lanes", [False, True])
@pytest.mark.parametrize("centre,refresh", [(False, False), (True, False), (True, True)])
def test_handoff_matches_pushes(T, paged, kv_lanes, centre, refresh):
    d = Dims(32768, 4096, 4096, 32, 32, 16384, 14336)
    N = d.N
    inv = json.load(open(CFG))["model"]["rope_inv_freq"]
    rng = np.random.default_rng(T)
    Kf, Vf = rng.standard_normal((T + 1, HKV, DH)), rng.standard_normal((T + 1, HKV, DH))
    ops = PlainOps()
    ops.kv_lanes = kv_lanes
    rt = Rt(ops, d)
    lin = lambda f: encode_linear_input(f, N, d.hid, d.hid)
    ref = ComplexKVCache(DH, centre=centre)
    rope = Rope(inv)
    for p in range(T + 1):
        k, v = (expanded_heads(F[p].ravel(), H, HKV, DH) for F in (Kf, Vf))
        cache_kv_push_packed_complex(rt, ref, lin(k) + 1j * lin(v), rope=rope, pos=p)
    Kr = np.stack([_rope_float(Kf[p], p, inv) for p in range(T + 1)])
    t_src, bases = 64, _bases(T, paged)
    nc = len(bases)

    def src(F, b, c):
        x = np.zeros(N)
        for lane in range(t_src):
            p = bases[c] + lane
            if c + 1 < nc and p >= bases[c + 1]:
                break
            if p > T:
                break
            for m in range(4):
                x[np.arange(DH) * 256 + t_src * m + lane] = F[p, 4 * b + m]
        return x

    def bos(F):
        x = np.zeros(N)
        x[np.arange(d.hid) * d.t] = expanded_heads(F[0].ravel(), H, HKV, DH)
        return x
    K = [[src(Kr, b, c) for c in range(nc)] for b in range(2)]
    V = [[src(Vf, b, c) for c in range(nc)] for b in range(2)]
    got = to_decode_cache(Rt(PlainOps(), d), K, V, T, bos(Kr), bos(Vf), bases=bases if paged else None,
                          k_ref=ref.k_ref if centre else None, refresh=(lambda c: c) if refresh else None)
    assert len(got.k_buckets) == len(ref.k_buckets) and len(got.k_pend) == len(ref.k_pend)
    assert (got.k_ref is None) == (ref.k_ref is None) and (ref.k_ref is None or np.allclose(got.k_ref, ref.k_ref))
    for a, b in zip(got.k_buckets + got.k_pend, ref.k_buckets + ref.k_pend):
        assert np.allclose(a, b, atol=1e-9)
    for a, b in zip(got.v_buckets, ref.v_buckets):
        assert np.allclose(a, 0 if b is None else b, atol=1e-9)
    assert got.k_count == ref.k_count and got.v_count == ref.v_count


def test_the_refresh_gets_the_values_at_their_own_size():
    """A chain switch leaves K and V times small factors: they are undone before the bootstrap, whose noise is absolute."""
    d = Dims(32768, 4096, 4096, 32, 32, 16384, 14336)
    N, T = d.N, 70
    rng = np.random.default_rng(2)
    K, V = ([[rng.standard_normal(N) for _ in range(2)] for _ in range(2)] for _ in range(2))
    f, bos, sizes = (2.0 ** -18, 2.0 ** -11), np.zeros(N), []
    small = lambda S, x: [[a * x for a in row] for row in S]

    def bootstrap(x):
        sizes.append((np.abs(x.real).max(), np.abs(x.imag).max()))
        return x + 1e-6 * rng.standard_normal(N)
    want = to_decode_cache(Rt(PlainOps(), d), K, V, T, bos, bos, refresh=lambda x: x)
    got = to_decode_cache(Rt(PlainOps(), d), small(K, f[0]), small(V, f[1]), T, bos, bos, scale=(1 / f[0], 1 / f[1]),
                          refresh=bootstrap)
    assert all(1 < min(s) and max(s) < 10 for s in sizes) and len(sizes) == 4
    for a, b in zip(got.k_buckets + got.k_pend + got.v_buckets, want.k_buckets + want.k_pend + want.v_buckets):
        assert np.allclose(a, b, atol=1e-4)


def test_handoff_cleanse_drops_imaginary_junk():
    d = Dims(32768, 4096, 4096, 32, 32, 16384, 14336)
    N, T = d.N, 70
    rng = np.random.default_rng(1)
    K = [[rng.standard_normal(N) for _ in range(2)] for _ in range(2)]
    V = [[rng.standard_normal(N) for _ in range(2)] for _ in range(2)]
    junk = lambda S: [[x + 1j * rng.standard_normal(N) for x in row] for row in S]
    bos = np.zeros(N)
    ref = to_decode_cache(Rt(PlainOps(), d), K, V, T, bos, bos)
    got = to_decode_cache(Rt(PlainOps(), d), junk(K), junk(V), T, bos, bos, cleanse=True)
    for a, b in zip(got.k_buckets + got.k_pend + got.v_buckets, ref.k_buckets + ref.k_pend + ref.v_buckets):
        assert np.allclose(a, b, atol=1e-9)
