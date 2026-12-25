"""impl.handoff_kdiag: the diagonal K cache built from the prefill's chunks is the one the pushes build (plain slots),
and on the numpy fake K leaves it where a push does."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from perseus.decoder.prefix import PlainOps, expanded_heads  # noqa: E402
from perseus.impl import handoff_kdiag as HD  # noqa: E402
from perseus.impl.attention import ComplexKVCache, Rope, cache_kv_push_packed_complex  # noqa: E402
from perseus.impl.layout import Dims, encode_linear_input  # noqa: E402
from perseus.impl.rt import Rt  # noqa: E402
from test_handoff_cpu import CFG, DH, H, HKV, _bases, _rope_float  # noqa: E402

D = Dims(32768, 4096, 4096, 32, 32, 16384, 14336)
KEYS = {16 * q for q in range(-13, 16) if q} | {r for r in range(-15, 16) if r} | {512 * a for a in range(1, 8)}


class Counting(PlainOps):
    """Rotations by the session's keys only; the numbers of rotations and refreshes."""
    rots = 0

    def rotate(self, a, k):
        assert k == 0 or k in KEYS, k
        self.rots += k != 0
        return super().rotate(a, k)

    def mult_const(self, a, re, im):
        return a * (re + 1j * im)

    def realize(self, a):
        return a


def _sources(Kr, T, bases):
    def src(b, c):
        x = np.zeros(D.N)
        for lane in range(64):
            p = bases[c] + lane
            if p > T or (c + 1 < len(bases) and p >= bases[c + 1]):
                break
            for m in range(4):
                x[np.arange(DH) * 256 + 64 * m + lane] = Kr[p, 4 * b + m]
        return x
    return [[src(b, c) for c in range(len(bases))] for b in range(2)]


@pytest.mark.parametrize("centre", [False, True])
@pytest.mark.parametrize("T,paged", [(40, False), (47, False), (63, False), (64, False), (120, False), (127, False),
                                     (128, True), (200, True), (255, True), (300, True), (511, True)])
def test_the_handed_cache_is_the_pushed_one(T, paged, centre, monkeypatch):
    monkeypatch.setenv("SM_KDIAG", "64")
    inv = json.load(open(CFG))["model"]["rope_inv_freq"]
    rng = np.random.default_rng(T)
    Kf, Vf = rng.standard_normal((T + 1, HKV, DH)), rng.standard_normal((T + 1, HKV, DH))
    ops = PlainOps()
    ops.kv_lanes = True
    rt = Rt(ops, D)
    lin = lambda f: encode_linear_input(f, D.N, D.hid, D.hid)
    ref = ComplexKVCache(DH, centre=centre)
    for p in range(T + 1):
        k, v = (expanded_heads(F[p].ravel(), H, HKV, DH) for F in (Kf, Vf))
        cache_kv_push_packed_complex(rt, ref, lin(k) + 1j * lin(v), rope=Rope(inv), pos=p)
    Kr = np.stack([_rope_float(Kf[p], p, inv) for p in range(T + 1)])
    bases = _bases(T, paged)
    bos = np.zeros(D.N)
    bos[np.arange(D.hid) * D.t] = expanded_heads(Kf[0].ravel(), H, HKV, DH)
    cnt = Counting()
    h, booted = Rt(cnt, D), []
    Y = HD.arrange(h, _sources(Kr, T, bases), T, bases, keys=KEYS, scale=3.0)
    V = [rng.standard_normal(D.N) for _ in range(2 * len(bases))]
    Y2, V2 = HD.refresh_pairs(cnt, Y, V, lambda p: (booted.append(1), p)[1], 0.5)
    got = HD.fold(h, Y2, T + 1, bos, 64, centre, keys=KEYS, scale=0.5 / 3.0)
    assert len(got) == len(ref.k_buckets) == 32
    for a, b in zip(got, ref.k_buckets):
        assert np.allclose(a, b, atol=1e-9)
    assert all(np.allclose(a, b, atol=1e-12) for a, b in zip(V2, V))
    if T in (127, 255, 511):                  # full: no refresh more than the source's K / V pairs
        assert len(booted) == 2 * len(bases)
    print(f"T={T}: {cnt.rots} rotations, {len(booted)} refreshes for {2 * len(bases)} K / V pairs")
