"""Prefill -> decode KV hand-off: the blocked GQA prefill's per-chunk K / V (post-RoPE, real, t' lanes) re-laid into
the decode's ComplexKVCache (cachemir_complex: K groups of t tokens over the expanded heads paired into complex
buckets, V in the d_head / 2 diagonal pair buckets). Masks and rotations only, no refresh (logs/prefill/HANDOFF.md)."""
from __future__ import annotations

import math

import numpy as np

from perseus.settings import switch_on

from .attention import ComplexKVCache, v_fold
from .poly import im_cleanse


def chain_switch(c, src, dst, device=None):
    """A ciphertext part's residues c (k, N) mod the primes src as residues mod dst (another chain's k primes, the
    prefill's chain to the decode's): round(c Q' / Q) mod Q', the CKKS modulus switch in RNS. With y_i = c_i (Q / q_i)^-1
    mod q_i, c'_j = sum_i y_i floor(Q' / q_i) + round(sum_i y_i frac(Q' / q_i)) mod q'_j (the CRT's v Q term vanishes
    mod Q'; frac is 0 for a prime both chains hold). The value's scale becomes Q' / Q times its own, the rounding adds a
    few units of noise; c as is on one chain. Integer products as float64 halves (exact below 2^53); on the GPU
    (torch) when there is one. Returns uint64 (k, N)."""
    import torch
    if list(src) == list(dst):
        return c
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    Q, Qd = math.prod(src), math.prod(dst)
    t = lambda v, dt=torch.int64: torch.as_tensor(np.asarray(v), dtype=dt, device=device)
    q, p = t(src)[:, None], t(dst)[:, None]
    y = torch.from_numpy(np.ascontiguousarray(c).astype(np.int64)).to(device)
    y = y % q * t([pow(Q // s % s, -1, s) for s in src])[:, None] % q
    F = t([[Qd // s % pj for s in src] for pj in dst], torch.float64)
    lo, hi = (F @ (y & 0x3FFF).double()).long(), (F @ (y >> 14).double()).long()
    R = torch.round(t([Qd % s / s for s in src], torch.float64) @ y.double()).long()
    return ((hi % p * 16384 + lo + R) % p).cpu().numpy().astype(np.uint64)


def rot_any(ops, x, s: int, keys=None):
    """rotate(x, s) by one loaded key, else two."""
    if s == 0:
        return x
    if keys is None or s in keys:
        return ops.rotate(x, s)
    for a in sorted(keys, key=abs, reverse=True):
        if s - a in keys:
            return ops.rotate(ops.rotate(x, a), s - a)
    raise KeyError(f"no rotation path for step {s}")


def k_pairing(n: int, t: int):
    """(buckets [(even, odd)], pending) group indices after n pushes (attention._pack_k_pair's rule)."""
    pend, buckets = [], []
    for c in range(1, n + 1):
        if (c - 1) % t == 0:
            pend.append((c - 1) // t)
        if len(pend) == 2 and c % t == 0:
            buckets.append(tuple(pend))
            pend = []
    return buckets, pend


def refresh_kv(ops, K, V, bootstrap, scale=(1.0, 1.0)):
    """(2K, 2V), each chunk pair refreshed by one bootstrap of K + iV and split by conjugation, as the decode's own cache
    write does (attention.cache_kv_push_packed_complex): once per hand-off, so that the states enter the decode where
    its own do and no position pays for their depth. `bootstrap(ct)` returns the refreshed ciphertext (on the device a
    program of its own, StreamedPlannedRun.refresh). `scale`: K's and V's factors (a chain switch's), undone before it:
    a bootstrap's noise is absolute, so a value that enters it 2^-k too small leaves it with 2^k the noise."""
    K2, V2 = [], []
    for kb, vb in zip(K, V):
        ks, vs = [], []
        for k, v in zip(kb, vb):
            if k is None:
                ks.append(None); vs.append(None)
                continue
            p = ops.add(ops.mult_const(k, scale[0], 0.0), ops.mult_const(v, 0.0, scale[1]))
            p = bootstrap(p)
            c = ops.conjugate(p)
            ks.append(ops.add(p, c))
            vs.append(ops.mult_i(ops.sub(c, p)))
        K2.append(ks); V2.append(vs)
    return K2, V2


def _doubled(ops, x, f: int):
    """x times the power of two f, by additions."""
    while f > 1:
        x, f = ops.add(x, x), f // 2
    return x


def to_decode_cache(rt, K, V, T: int, bos_k, bos_v, t_src: int = 64, hg: int = 4, G: int = 4, keys=None,
                    tag: str = "ho", layer: int = 0, cleanse: bool = False, bases=None, scale=(1.0, 1.0), k_ref=None,
                    refresh=None):
    """K[b][c], V[b][c]: KV block b (KV heads hg b .. hg b + hg - 1 at local j hg + m), real chunk c (positions
    bases[c] + lane, default 1 + t_src c); bos_k / bos_v: position 0's decode-layout group vectors. Decode geometry
    from rt.dims. `cleanse`: keep only the real part of the sources (the pairing puts a group on the imaginary half).
    `scale`: K's and V's factors on their first masks (a chain switch's Q / Q', chain_switch). `k_ref`: a cache
    centred on key 0 (ComplexKVCache.centre): its k_ref slot vector (the BOS push's, prefix.plain_cache); every key
    is held minus key 0 (public: bos_k), and k_ref joins the states as a public value at the K groups' metadata. `refresh`: K and V
    refreshed first by this bootstrap (refresh_kv)."""
    ops, d = rt.ops, rt.dims
    if refresh is not None:
        K, V = refresh_kv(ops, K, V, refresh, scale)
        scale = (0.5, 0.5)
    sc = 0.5 if cleanse else 1.0
    N, t, tH, dh = d.N, d.t, d.tH, d.d_head
    n = T + 1
    ng = (n + t - 1) // t
    sub = np.arange(N) % tH
    lane, m_of = sub % t_src, sub // t_src

    def groups(S, bos, kind, f):
        out = [None] * ng
        for b, chunks in enumerate(S):
            for c, x in enumerate(chunks):
                if x is None:
                    continue
                if cleanse:
                    x = im_cleanse(ops, x)
                b0 = 1 + t_src * c if bases is None else bases[c]
                last = min(t_src, T + 1 - b0)
                if bases is not None and c + 1 < len(bases):
                    last = min(last, bases[c + 1] - b0)       # page 0's last lane is empty
                for g in range(ng):
                    lo, hi = max(t * g - b0, 0), min(t * g + t - b0, last)
                    if lo >= hi:
                        continue
                    for m in range(hg):
                        mk = (tag + ".grp", lo, hi, m, sc * f)
                        y = rt.mult_mask(x, mk, lambda lo=lo, hi=hi, m=m:
                                         sc * f * ((m_of == m) & (lane >= lo) & (lane < hi)).astype(float))
                        s = t * g - b0 + m * (t_src - G * t) - b * hg * G * t
                        y = rot_any(ops, y, s, keys)
                        out[g] = y if out[g] is None else ops.add(out[g], y)
        for g in range(ng):
            r = t
            while r < G * t:
                out[g] = ops.add(out[g], rot_any(ops, out[g], -r, keys))
                r *= 2
        bos = np.asarray(bos, dtype=np.float64)
        if kind == "v":                 # the diagonal masks after it pay the rescale a plaintext add forces
            out[0] = rt.add_mask(out[0], (tag + ".bos", kind, layer), lambda: bos)
            return out
        for g in range(ng if k_ref is not None else 1):
            # K's BOS (centred: key 0 off every key's lane, position 0's left 0) as a product at the groups' metadata
            pat = (bos if g == 0 else 0.0) - (sum(np.roll(bos, j) for j in range(t) if t * g + j < n)
                                              if k_ref is not None else 0.0)
            out[g] = ops.add(out[g], rt.mult_mask(one, (tag + ".kpub", layer, g, n, k_ref is not None),
                                                  lambda pat=pat: pat))
        return out

    if switch_on("SM_KDIAG"):
        raise ValueError("SM_KDIAG: the hand-off builds the K buckets, not the diagonal cache")
    # ones at K's products' metadata: a public vector times it lands where the masks leave the groups, every state
    # with its rescale pending (a plaintext added to a product pays it: a level for nothing)
    x0 = next(x for ch in K for x in ch if x is not None)
    one = ops.sub(x0, x0)
    ops.realize(one)
    one = rt.add_mask(one, (tag + ".one",), lambda: np.ones(N))
    kv = ComplexKVCache(dh, centre=k_ref is not None, fold=v_fold(d))
    GK = groups(K, bos_k, "k", scale[0])
    bk, pend = k_pairing(n, t)
    kv.k_buckets = [ops.add(GK[a], ops.mult_i(GK[b])) for a, b in bk]
    kv.k_pend = [GK[a] for a in pend]
    if k_ref is not None:
        kv.k_ref = rt.mult_mask(one, (tag + ".kref", layer), lambda: np.asarray(k_ref))
    GV = groups(V, bos_v, "v", scale[1])
    blk = np.arange(N) // tH
    C = {}
    for g in range(-1, ng):
        re = GV[g] if g >= 0 else None
        im = ops.mult_i(GV[g + 1]) if g + 1 < ng else None
        C[g] = re if im is None else (im if re is None else ops.add(re, im))
    P = kv.v_fold
    if P:           # summed V buckets: F blocks a selector, on C times F (push._vfold_item)
        if n > P * t:
            raise ValueError(f"KV_V_FOLD={P} holds {P * t} keys")
        F = dh // P
        # doubled behind the groups' pending rescale (the selector product pays it either way): a rescale of the double
        # rounds differently, and every residue of a summed bucket is the sum of the buckets it replaces
        C = {g: _doubled(ops, ops.realize(cg), F) for g, cg in C.items()}
    for p in range(len(kv.v_buckets)):
        acc = None
        for g, cg in C.items():
            j = (g - 2 * p) % (P or dh)
            if P:
                y = rt.mult_mask(cg, (tag + ".vdiagf", j, P), lambda j=j: (blk % P == j).astype(float) / F)
            else:
                y = rt.mult_mask(cg, (tag + ".vdiag", j), lambda j=j: (blk == j).astype(float))
            acc = y if acc is None else ops.add(acc, y)
        kv.v_buckets[p] = acc
    kv.k_count = kv.v_count = n
    return kv
