"""Prefill -> decode hand-off of K for the diagonal K cache (SM_KDIAG, attention._kdiag_deal): the blocked prefill's
chunks into the P / 2 stored ciphertexts, in two halves around the hand-off's refresh.

Block i of stored ciphertext (giant b, baby a), before its rotation by 2 a blocks, holds key group g = i - 2 (a + B b) on
the real axis and g - 1 on the imaginary one: with every block's groups rolled by its own index beforehand (`arrange`:
group position pi = g - i mod Q, Q >= the groups held) that is ONE position for all blocks, a rotation and one mask
(`fold`). `arrange` is two mask products and runs before the refresh, on few limbs; `fold` is one, a level down, so K
enters the decode where its own pushes leave it. Q / G ciphertexts are refreshed between the two, as many as the source
has chunks at a full power of two of groups. For more than attention._KDIAG_FROM keys: up to there the decode's cache is
the buckets."""
from __future__ import annotations

import numpy as np

from .attention import _KDIAG_B, _KDIAG_FROM, _rescaled


def group_period(n: int, t: int, gs: int = 8) -> int:
    """Q: the power of two of groups `arrange` packs for n keys (at least one source chunk's gs)."""
    q, ng = gs, -(-n // t)
    while q < ng:
        q *= 2
    return q


def _rotations(ops, x, steps, keys):
    """{s: rotate(x, s)}: hoisted where the keys hold s, else over a hoisted first step."""
    out, rest = {}, {}
    near = [] if keys is None else sorted(keys, key=abs)
    for s in sorted(set(steps)):
        if s == 0:
            out[0] = x
        elif keys is None or s in keys:
            rest.setdefault(0, []).append(s)
        else:       # the first step already taken for another s if there is one, else the smallest
            r = next((r for r in list(rest) + near if r and s - r in keys), None)
            if r is None:
                raise KeyError(f"no rotation path for step {s}")
            rest.setdefault(r, []).append(s)
    first = [r for r in rest if r]
    base = dict(zip(first, ops.rotate_many(x, first))) if first else {}
    base[0] = x
    for r, ss in rest.items():
        out.update(zip(ss, ops.rotate_many(base[r], [s - r for s in ss])))
    return out


def arrange(rt, K, T: int, bases, t_src: int = 64, hg: int = 4, G: int = 4, keys=None, tag: str = "ho",
            scale: float = 1.0):
    """K[b][c] (handoff.to_decode_cache's sources: KV heads hg b + m at slots t_src m + lane of every feature block,
    lane = position - bases[c]; None = empty) as Q / G real ciphertexts: number u holds in block i, at slot
    G t h + t p + l of KV head h, key t g + l of group g = G u + p + i (mod Q). Position 0 (public) and the positions
    past T are 0. Two mask products; `scale`: a factor on the second."""
    ops, d = rt.ops, rt.dims
    N, t, tH = d.N, d.t, d.tH
    gs, w = t_src // t, G * t
    if gs % G or len(K) * hg * w != tH or gs * t != t_src:
        raise ValueError(f"arrange: {len(K)} blocks of {hg} KV heads x {t_src} lanes in tH = {tH}")
    Q, half = group_period(T + 1, t, gs), gs // G
    slot = np.arange(N)
    blk, sub = slot // tH, slot % tH
    p8, l = sub % t_src // t, sub % t
    key_of = [t * ((gs * u + p8 + blk) % Q) + l for u in range(Q // gs)]      # the key every slot of target u wants
    out = [None] * (Q // G)
    add = lambda acc, y: y if acc is None else ops.add(acc, y)
    for kb, chunks in enumerate(K):
        Z = [None] * (Q // gs)
        for c, x in enumerate(chunks):
            if x is None:
                continue
            b0 = bases[c]
            last = min(t_src, T + 1 - b0, *([bases[c + 1] - b0] if c + 1 < len(bases) else []))
            terms = []              # (target, rotation)
            for u, key in enumerate(key_of):
                ok = (key >= max(b0, 1)) & (key < b0 + last)
                terms += [(u, int(s)) for s in np.unique((key - b0 - t * p8 - l)[ok])]
            if not terms:
                continue
            rot = _rotations(ops, x, [s for _, s in terms], keys)
            for u, s in terms:
                def build(u=u, s=s):
                    key = key_of[u]
                    return ((key >= max(b0, 1)) & (key < b0 + last) & (key - b0 - t * p8 - l == s)).astype(float)
                Z[u] = add(Z[u], rt.mult_mask(rot[s], (tag + ".kd1", T, b0, last, u, s), build))
        for u, z in enumerate(Z):
            if z is None:
                continue
            for h2 in range(half):
                for m in range(hg):
                    y = rt.mult_mask(z, (tag + ".kd2", m, h2, scale), lambda m=m, h2=h2:
                                     scale * ((sub // t_src == m) & (p8 // G == h2)).astype(float))
                    s = t_src * m + w * h2 - w * (hg * kb + m)
                    out[u * half + h2] = add(out[u * half + h2], _rotations(ops, y, [s], keys)[s])
    return out


def refresh_pairs(ops, Ks, Vs, bootstrap, v_scale: float = 1.0):
    """(2 K, 2 V) of two lists of real ciphertexts (None = empty), refreshed two at a time as K + i v_scale V
    (handoff.refresh_kv with a K list of its own length; K's factor is `arrange`'s)."""
    n = max(len(Ks), len(Vs))
    K2, V2 = [None] * len(Ks), [None] * len(Vs)
    for i in range(n):
        k = Ks[i] if i < len(Ks) else None
        v = Vs[i] if i < len(Vs) else None
        if k is None and v is None:
            continue
        if v is not None:
            v = ops.mult_const(v, 0.0, v_scale)
        p = bootstrap(k if v is None else v if k is None else ops.add(k, v))
        c = ops.conjugate(p)
        if k is not None:
            K2[i] = ops.add(p, c)
        if v is not None:
            V2[i] = ops.mult_i(ops.sub(c, p))
    return K2, V2


def _bos_arranged(bos_k, d, G: int, Q: int, n: int, centre: bool):
    """`arrange`'s layout of the public part: key 0 (`centre`: minus key 0 on every key held but itself, which is 0).
    Q / G vectors. bos_k: key 0's decode-layout vector (expanded head h at slot t h)."""
    N, t, tH = d.N, d.t, d.tH
    slot = np.arange(N)
    blk, sub = slot // tH, slot % tH
    k0 = bos_k[blk * tH + sub // (G * t) * (G * t)]
    out = np.zeros((Q // G, N))
    for u in range(Q // G):
        key = t * ((G * u + sub % (G * t) // t + blk) % Q) + sub % t
        out[u] = np.where((key > 0) & (key < n), -k0, 0.0) if centre else np.where(key == 0, k0, 0.0)
    return out


def fold(rt, Y, n: int, bos_k, P: int, centre: bool, G: int = 4, gs: int = 8, keys=None, tag: str = "ho", layer: int = 0,
         scale: float = 1.0):
    """The P / 2 stored ciphertexts of a diagonal cache of n keys (attention._kdiag_push's, position by position) from
    `arrange`'s Y (times 1 / scale). bos_k: position 0's decode-layout group vector, public; `centre`: every key minus
    key 0. One mask product, a level below Y's (where the pushes' second mask leaves the states)."""
    ops, d = rt.ops, rt.dims
    N, t, tH, B = d.N, d.t, d.tH, _KDIAG_B
    Q = group_period(n, t, gs)
    if len(Y) != Q // G or Q > P or not _KDIAG_FROM < n <= P * t:
        raise ValueError(f"fold: {len(Y)} ciphertexts for {n} keys (Q = {Q}, P = {P})")
    slot = np.arange(N)
    blk, sub = slot // tH, slot % tH
    pub = _bos_arranged(np.real(np.asarray(bos_k)).astype(np.float64), d, G, Q, n, centre) / scale

    def enter(y, u):
        y = _rescaled(ops, rt.add_mask(y, (tag + ".kdbos", layer, n, u, scale, centre), lambda: pub[u]))
        return ops.level_to(y, ops.level(y) + ops.unit) if hasattr(ops, "level_to") else y
    Y = [None if y is None else enter(y, u) for u, y in enumerate(Y)]
    # what each stored ciphertext reads: (axis, position pi, its group's offset) at baby a, giant b
    want = {(b, a): [(unit, (-2 * a - 2 * B * b - off) % Q, off) for off, unit in ((0, 1.0), (1, 1j))]
            for b in range(P // 2 // B) for a in range(B)}
    lanes = {}                     # Y[u] with position p at p = 0
    for u, y in enumerate(Y):
        ps = sorted({pi % G for v in want.values() for _, pi, _ in v if pi // G == u})
        if y is not None:
            lanes.update({(u, s // t): r for s, r in _rotations(ops, y, [t * p for p in ps], keys).items()})
    src = {}
    for pi in sorted({pi for v in want.values() for _, pi, _ in v}):
        if divmod(pi, G) not in lanes:
            continue
        need = sorted({a for (b, a), v in want.items() for _, q, _ in v if q == pi})
        for s, r in _rotations(ops, lanes[divmod(pi, G)], [2 * a * tH for a in need], keys).items():
            src[pi, s // (2 * tH)] = r
    out = []
    for b in range(P // 2 // B):
        for a in range(B):
            by_pi, acc = {}, None
            for unit, pi, off in want[b, a]:
                by_pi.setdefault(pi, []).append((unit, off))
            for pi, parts in by_pi.items():
                if (pi, a) not in src:
                    continue

                def build(parts=tuple(parts)):
                    m = np.zeros(N, dtype=np.complex128)
                    for unit, off in parts:
                        m[(sub % (G * t) < t) & ((blk - 2 * B * b - off) % P < Q)] += unit * scale
                    return m
                y = rt.mult_mask(src[pi, a], (tag + ".kd3", P, Q, b, a, pi, scale), build)
                acc = y if acc is None else ops.add(acc, y)
            r = t
            while acc is not None and r < G * t:         # each KV head's G query heads
                acc = ops.add(acc, _rotations(ops, acc, [-r], keys)[-r])
                r *= 2
            out.append(acc)
    if any(c is None for c in out):
        x0 = next(c for c in out if c is not None)
        out = [ops.sub(x0, x0) if c is None else c for c in out]
    return out
