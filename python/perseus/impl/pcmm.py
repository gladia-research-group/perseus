"""Plaintext-ciphertext matrix products at the StC-first split point of the bootstrap (ePrint 2024/1284 Alg. 2;
Sylph, arXiv 2601.18511): y = x W on the dense token layout via ring switch + int8 GEMM (FIDESlib Pcmm.cuh).
Needs FIDESLIB_BTS_STC_FIRST=2 and FIDESLIB_BTS_STC_FIRST_STAGED_ONLY=1."""
from __future__ import annotations

import contextlib
import hashlib
import math
import os
import secrets
import time
from dataclasses import dataclass

import numpy as np

N, S_SWITCH = 1 << 16, 16
N1 = N // S_SWITCH
SIGMA = 3.2


def brev(x, bits):
    x = np.asarray(x, dtype=np.int64)
    out = np.zeros_like(x)
    for b in range(bits):
        out |= ((x >> b) & 1) << (bits - 1 - b)
    return out


@dataclass(frozen=True)
class Shape:
    """MLWE shape for t lanes: pieces of degree np = 2t, rank r = N1 / np, nch = 16 r channels."""
    t: int

    @property
    def np(self): return 2 * self.t
    @property
    def r(self): return N1 // self.np
    @property
    def nch(self): return S_SWITCH * self.r

    def ch_of_row(self):
        """Channel held by GEMM row sub * r + comp (folded into W)."""
        idx = np.arange(self.nch)
        return brev(idx // self.r + S_SWITCH * (idx % self.r), self.nch.bit_length() - 1)


# ── primes / negacyclic NTT (numpy, key generation only) ──────────────────────────────────────────────────────────

def _is_prime(p):
    if p < 2:
        return False
    for f in (2, 3, 5, 7, 11, 13):
        if p % f == 0:
            return p == f
    d, s = p - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23):
        x = pow(a, d, p)
        if x in (1, p - 1):
            continue
        for _ in range(s - 1):
            x = x * x % p
            if x == p - 1:
                break
        else:
            return False
    return True


def find_prime(bits, m, avoid):
    p = ((1 << bits) - 1) // m * m + 1
    while p > (1 << (bits - 1)):
        if p not in avoid and _is_prime(p):
            return p
        p -= m
    raise ValueError("no prime")


def _primitive_root(p):
    x, fs, f = p - 1, [], 2
    while f * f <= x:
        if x % f == 0:
            fs.append(f)
            while x % f == 0:
                x //= f
        f += 1
    if x > 1:
        fs.append(x)
    g = 2
    while not all(pow(g, (p - 1) // f, p) != 1 for f in fs):
        g += 1
    return g


def _powers(w, n, p):
    B = 256
    base = np.empty(min(B, n), dtype=np.int64)
    acc = 1
    for j in range(len(base)):
        base[j] = acc
        acc = acc * w % p
    out = np.empty(n, dtype=np.int64)
    blk = 1
    for j0 in range(0, n, B):
        m = min(B, n - j0)
        out[j0:j0 + m] = base[:m] * blk % p
        blk = blk * acc % p
    return out


_TAB = {}


def _tables(p, n):
    if (p, n) not in _TAB:
        assert (p - 1) % (2 * n) == 0
        psi = pow(_primitive_root(p), (p - 1) // (2 * n), p)
        rev = brev(np.arange(n), n.bit_length() - 1)
        om = psi * psi % p
        iom = pow(om, p - 2, p)
        st, ist, ln = [], [], 2
        while ln <= n:
            st.append(_powers(pow(om, n // ln, p), ln // 2, p))
            ist.append(_powers(pow(iom, n // ln, p), ln // 2, p))
            ln *= 2
        _TAB[(p, n)] = (psi, _powers(psi, n, p), _powers(pow(psi, p - 2, p), n, p), rev, st, ist, pow(n, p - 2, p))
    return _TAB[(p, n)]


def _cyclic(a, p, rev, stages):
    n = a.shape[-1]
    a = a[..., rev]
    ln = 2
    for w in stages:
        a = a.reshape(a.shape[:-1] + (n // ln, ln))
        u, v = a[..., : ln // 2], a[..., ln // 2:] * w % p
        a = np.concatenate([(u + v) % p, (u - v) % p], axis=-1).reshape(a.shape[:-2] + (n,))
        ln *= 2
    return a


def _polymul(a, b, p):
    _, pp, ip, rev, st, ist, ninv = _tables(p, a.shape[-1])
    fa = _cyclic(a % p * pp % p, p, rev, st)
    fb = _cyclic(b % p * pp % p, p, rev, st)
    return _cyclic(fa * fb % p, p, rev, ist) * ninv % p * ip % p


def _twiddles(p, n):
    """psi^brev(k), psi^-brev(k) (k < n) and n^-1: the device's NTT tables."""
    _, pp, ip, rev, _, _, ninv = _tables(p, n)
    return pp[rev].astype(np.uint32), ip[rev].astype(np.uint32), ninv


class KeyRng:
    """Key-material sampler: SHAKE-256 in counter mode under a fresh 256-bit OS key (numpy's generators are not
    cryptographic, and a seeded one publishes the keys)."""

    def __init__(self):
        self._key, self._ctr = secrets.token_bytes(32), 0

    def _bytes(self, n):
        self._ctr += 1
        return hashlib.shake_256(self._key + self._ctr.to_bytes(8, "little")).digest(n)

    def integers(self, lo, hi, size, dtype=np.int64):
        """Uniform on [lo, hi), hi - lo <= 2^32, by rejection."""
        m = hi - lo
        lim = (1 << 32) // m * m
        out, k = [], 0
        while k < size:
            u = np.frombuffer(self._bytes(4 * ((size - k) * (1 << 32) // lim + 64)), dtype=np.uint32).astype(np.int64)
            u = u[u < lim][: size - k] % m
            out.append(u)
            k += u.size
        return (np.concatenate(out) + lo).astype(dtype)

    def normal(self, mu, sigma, size):
        """Box-Muller on 53-bit uniforms."""
        h = (size + 1) // 2
        u = (np.frombuffer(self._bytes(16 * h), dtype=np.uint64) >> np.uint64(11)).astype(np.float64) / 2.0 ** 53
        r = np.sqrt(-2.0 * np.log(1.0 - u[:h]))
        z = np.concatenate([r * np.cos(2 * np.pi * u[h:]), r * np.sin(2 * np.pi * u[h:])])
        return mu + sigma * z[:size]


def _ks_key(s_from, s_to, q, P, rng):
    """[digit][prime][a, b][n] coefficient form: key_j = (a, -a s_to + e + P (Q / q_j) s_from) over q + [P]."""
    n = s_from.shape[-1]
    Q = math.prod(q)
    big = list(q) + [P]
    out = np.empty((len(q), len(big), 2, n), dtype=np.uint32)
    for j, qj in enumerate(q):
        g = P * (Q // qj)
        e = np.rint(rng.normal(0, SIGMA, size=n)).astype(np.int64)
        for i, p in enumerate(big):
            a = rng.integers(0, p, size=n, dtype=np.int64)
            b = (-_polymul(a, s_to % p, p) + e + s_from % p * (g % p)) % p
            out[j, i, 0], out[j, i, 1] = a, b
    return out


def make_keys(sk, split_moduli, t):
    """Device key dict for bts.pcmm_keys: ring-switch keys to s'(X^16) and back, r pack keys, over {q0, q1, P}."""
    sh = Shape(t)
    rng = KeyRng()
    q = [int(m) for m in split_moduli[:2]]
    P = find_prime(31, 2 * N, set(int(m) for m in split_moduli))
    sk = np.asarray(sk, dtype=np.int64)
    s1 = rng.integers(-1, 2, size=N1).astype(np.int64)
    emb = np.zeros(N, dtype=np.int64)
    emb[::S_SWITCH] = s1
    comp = s1.reshape(sh.np, sh.r).T                      # s_l = component l of s'
    pack = []
    for l in range(sh.r):
        e = np.zeros(N1, dtype=np.int64)
        e[::sh.r] = comp[l]
        pack.append(_ks_key(e, s1, q, P, rng))
    big = q + [P]
    d = dict(primes=np.array(big, dtype=np.uint32), split=np.array([int(m) for m in split_moduli], dtype=np.uint32),
             psi16=[], ipsi16=[], psi12=[], ipsi12=[], ninv16=[], ninv12=[])
    for p in big:
        a, b, ni = _twiddles(p, N); d["psi16"].append(a); d["ipsi16"].append(b); d["ninv16"].append(ni)
        a, b, ni = _twiddles(p, N1); d["psi12"].append(a); d["ipsi12"].append(b); d["ninv12"].append(ni)
    d["ninv16"] = np.array(d["ninv16"], dtype=np.uint32)
    d["ninv12"] = np.array(d["ninv12"], dtype=np.uint32)
    d["fwd"] = _ks_key(sk, emb, q, P, rng).ravel()
    d["back"] = _ks_key(emb, sk, q, P, rng).ravel()
    d["pack"] = np.stack(pack).ravel()
    return d


# ── weights ─────────────────────────────────────────────────────────────────────────────────────────────────────────

def digit_planes(Wi, n_planes):
    """Balanced base-256 digits of an integer matrix: (n_planes, ...) int8 with Wi = sum_u planes[u] 256^u. An int32
    matrix stays int32 (half the memory traffic; exact while |Wi| < 2^31, which encode's scale bounds)."""
    v = np.array(Wi, dtype=np.int32 if np.asarray(Wi).dtype == np.int32 else np.int64)
    out = np.empty((n_planes,) + v.shape, dtype=np.int8)
    for u in range(n_planes):
        out[u] = v.astype(np.int8)                 # the low byte read as int8 is the balanced digit
        v -= out[u]
        v >>= 8
    if np.any(v):
        raise ValueError("digit_planes: the matrix needs more planes")
    return out


def from_planes(Wd):
    acc = np.zeros(Wd.shape[1:], dtype=np.int64)
    for u in reversed(range(Wd.shape[0])):
        acc = acc * 256 + Wd[u]
    return acc


_DEFER = None           # (executor, [(PcmmLinear, future of its Wd)]) while deferred_planes is active


@contextlib.contextmanager
def deferred_planes(workers):
    """PcmmLinear.encode inside the block returns at once with Wd None and its digit planes computed on `workers`
    threads (numpy releases the GIL); leaving the block waits for them all and sets each linear's Wd. For a
    recorder's twin (fakecap.CapCt.novec): its op stream reads a linear's shape, scale, shift and bias, never Wd."""
    global _DEFER
    from concurrent.futures import ThreadPoolExecutor
    prev, ex = _DEFER, ThreadPoolExecutor(max(1, int(workers)), thread_name_prefix="pcmm-planes")
    jobs = []
    _DEFER = (ex, jobs)
    try:
        yield jobs
    finally:
        _DEFER = prev
        try:
            for lin, fut in jobs:
                lin.Wd = fut.result()
        finally:
            ex.shutdown(wait=True)


def weight_bits():
    """PF_PCMM_WBITS (default 16): integer weight width (8 bits per digit plane)."""
    return int(os.environ.get("PF_PCMM_WBITS", "16"))


@dataclass
class PcmmLinear:
    """y = x W (+ bias), W (n_in nch, n_out nch) as int8 digit planes Wd (nW, out, in) in channel order; w_scale is a
    power of two, `shift` puts |y| / 2^shift in the bootstrap input band."""
    n_in: int
    n_out: int
    Wd: np.ndarray
    w_scale: float
    shift: int
    bias: list | None = None
    name: str | None = None
    t: int = 0                  # token lanes (0: the runtime's)

    @classmethod
    def encode(cls, W, t, scale=1.0, bias=None, shift=0, name=None, wbits=None, ws=None, defer=True):
        """`ws`: the weight scale (a power of two; default: the largest that keeps W in the digits' reach), for a linear
        split into parts that must share one scale and stamp (sana.fold's folded outputs). `defer=False`: the planes
        now even inside deferred_planes (a caller that writes them out)."""
        sh = Shape(t)
        wbits = wbits or weight_bits()
        W = np.asarray(W, dtype=np.float64) * scale
        n_in, n_out = W.shape[0] // sh.nch, W.shape[1] // sh.nch
        assert W.shape == (n_in * sh.nch, n_out * sh.nch), "W must be whole nch blocks"
        nb = (wbits + 7) // 8
        top = min(2 ** (wbits - 1) - 1, 127 * (256 ** nb - 1) // 255)      # the balanced digits' reach
        ws = ws if ws is not None else 2.0 ** math.floor(math.log2(top / np.abs(W).max()))
        assert np.abs(W).max() * ws <= top, "pcmm: the weight scale overflows the digits"

        def planes():
            # |W ws| <= top < 2^(8 nb): int32 holds it for nb <= 3
            Wt = np.rint(W.T * ws).astype(np.int32 if nb <= 3 else np.int64)
            perm = sh.ch_of_row()
            Wi = np.empty_like(Wt)
            for o in range(n_out):
                for c in range(n_in):
                    blk = Wt[o * sh.nch:(o + 1) * sh.nch, c * sh.nch:(c + 1) * sh.nch]
                    Wi[o * sh.nch:(o + 1) * sh.nch, c * sh.nch:(c + 1) * sh.nch] = blk[perm[:, None], perm[None, :]]
            return digit_planes(Wi, nb)
        bvec = None
        if bias is not None:
            bias = np.asarray(bias, dtype=np.float64) * scale
            bvec = [np.repeat(bias[m * sh.nch:(m + 1) * sh.nch], t) for m in range(n_out)]
        if _DEFER is not None and defer:     # deferred_planes: the planes on its workers, Wd set when it exits
            lin = cls(n_in, n_out, None, ws, int(shift), bvec, name, int(t))
            _DEFER[1].append((lin, _DEFER[0].submit(planes)))
            return lin
        return cls(n_in, n_out, planes(), ws, int(shift), bvec, name, int(t))


# ── band shifts ─────────────────────────────────────────────────────────────────────────────────────────────────────
# PF_PCMM_CALIB=<json>: a fake run records each linear's max |y|; PF_PCMM_CALIB_IN=<json>: shifts from it
# (PF_PCMM_MARGIN, PF_PCMM_BAND); PF_PCMM_SHIFT forces one shift.
_calib: dict = {}
_shifts = None


def band_shift(name):
    global _shifts
    import json
    if os.environ.get("PF_PCMM_SHIFT"):
        return int(os.environ["PF_PCMM_SHIFT"])
    if os.environ.get("PF_PCMM_CALIB"):
        return 0                                   # calibrating: the fake is exact whatever the shift
    if _shifts is None:
        path = os.environ.get("PF_PCMM_CALIB_IN", "")
        _shifts = json.load(open(path)) if path else {}
    if name not in _shifts:
        raise KeyError(f"pcmm: no calibrated max |y| for {name} (PF_PCMM_CALIB_IN / PF_PCMM_SHIFT)")
    band = float(os.environ.get("PF_PCMM_BAND", "0.25"))
    ymax = _shifts[name] * float(os.environ.get("PF_PCMM_MARGIN", "1.5"))
    return max(0, math.ceil(math.log2(ymax / band)))


def _record_calib(name, ys):
    import json
    path = os.environ.get("PF_PCMM_CALIB", "")
    if not path or not name:
        return
    m = max(float(np.abs(y).max()) for y in ys)
    _calib[name] = max(_calib.get(name, 0.0), m)
    with open(path, "w") as f:
        json.dump(_calib, f, indent=1, sort_keys=True)


# PF_PCMM_PHASES=1 (diagnostic: syncs every phase): per-phase wall of the output finishes, printed at exit
_PHASES = {} if os.environ.get("PF_PCMM_PHASES", "0") not in ("", "0") else None
_INTERLEAVE = int(os.environ.get("PF_PCMM_INTERLEAVE", "0") or 0)
# PF_MM_SYNC=1 (diagnostic): device syncs around the PCMM / CCMM stages so t_in / t_mm / t_out time them; off, stream
# order carries the work (-4.9 s of 161 on the Llama 128-token prefill)
MM_SYNC = any(os.environ.get(k, "0") not in ("", "0") for k in ("PF_MM_SYNC", "PF_MM_TSYNC"))   # PF_MM_TSYNC: dev's name
# PF_FINISH_GRAPH=1: each output refresh as one bts.finish_stc_first call (a CUDA graph per shape with
# FIDESLIB_FINISH_GRAPH=1) instead of the per-stage calls
FINISH_GRAPH = os.environ.get("PF_FINISH_GRAPH", "0") not in ("", "0")
# PF_PCMM_RAISE="gate_up:1,qkv:3": the finishes of those linears raise d composite levels below the top (the route's raise
# variant, their outputs land 2 d level units deeper, where the consumer has the slack); "gate_up:1:0-23" only on blocks 0..23
_RAISE = [e.split(":") for e in os.environ.get("PF_PCMM_RAISE", "").split(",") if e]
# PF_PCMM_RAISE_HI: PF_PCMM_RAISE's syntax for the second half of a linear's outputs (gate_up: the up half, whose
# refresh only feeds the GLU product, can land lower than the gate half that feeds the SiLU)
_RAISE_HI = [e.split(":") for e in os.environ.get("PF_PCMM_RAISE_HI", "").split(",") if e]
# PF_PCMM_RAISE_OUT="qkv:2:5,qkv:1:4:1-1": output m of those linears raises d levels below the top ("linear:m:d", on
# blocks lo..hi when named), ahead of PF_PCMM_RAISE_HI / PF_PCMM_RAISE: the finishes whose consumers have the slack
# (the planner's deliberate-drop probe, PLAN_RAISE_DELIB)
_RAISE_OUT = [e.split(":") for e in os.environ.get("PF_PCMM_RAISE_OUT", "").split(",") if e]
# PF_PCMM_RAISE_UP=d[:lo-hi] (pr9's spelling of the same lever): PF_PCMM_RAISE_HI=gate_up:d[:lo-hi]
if os.environ.get("PF_PCMM_RAISE_UP"):
    _RAISE_HI.append(["gate_up"] + os.environ["PF_PCMM_RAISE_UP"].split(":"))
# PF_PCMM_BATCH=K (2..4, default 4; 0 = one finish at a time): the output finishes in groups of K, each CtS stage batched
# (bts.cts_stage_batch). It takes precedence over PF_PCMM_INTERLEAVE / PF_PCMM_LANES / PF_FINISH_GRAPH
# (10-19 A/B with DISCARD_SCRATCH: Llama pf128 -2.3..-2.9 s, BERT -0.9, GPT-2 pf128 -0.3..-0.7, ViT -1.6..-2.5 s/image)
_BATCH = int(os.environ.get("PF_PCMM_BATCH", "4") or 0)
if _BATCH > 4:
    raise ValueError(f"PF_PCMM_BATCH={_BATCH}: at most 4")
# PF_PCMM_BATCH_DROPS=1 (default): with per-output drops (PF_PCMM_RAISE_HI), batch the outputs of each drop together
_BATCH_DROPS = os.environ.get("PF_PCMM_BATCH_DROPS", "1") not in ("", "0")
# PF_PCMM_LANES=n: consecutive output finishes rotate over n key-switch workspaces (bts.ks_lane; 1 means 2, at most 4), so
# independent refreshes do not serialize on one workspace and overlap on the GPU
_DBG = os.environ.get("PF_PCMM_DBG", "0") not in ("", "0")   # diagnostic: first call's input / output fingerprints
# PF_FUSE_PROBE=dir (diagnostic): the first b0.out call's inputs decrypted before and after the StC-first input
# transform (slot vectors of the coefficient-form ciphertexts) -> dir/pcmm_out_in.npz
_PROBE = os.environ.get("PF_FUSE_PROBE", "")
_LANES = min(max(int(os.environ.get("PF_PCMM_LANES", "0") or 0), 2), 4) if os.environ.get("PF_PCMM_LANES", "0") not in ("", "0") else 0


def _raise_of(lin, table=None):
    """A linear's raise drop from `table` (PF_PCMM_RAISE's entries "name:d[:lo-hi]"). The name matches the linear's
    last part ("qkv"), or with a model prefix its block part's letters too ("g.qkv": Gemma's g<k>.qkv, not SANA's
    b<k>.qkv); the block number is the block part's (a step prefix "s<k>." skipped: SANA's s2.b<k>.qkv is block k)."""
    parts = (lin.name or "").split(".")
    if len(parts) > 2 and parts[0][:1] == "s" and parts[0][1:].isdigit():
        parts = parts[1:]
    blk = int(parts[0][1:]) if len(parts) > 1 and parts[0][1:].isdigit() else None
    model = parts[0][:1] if len(parts) > 1 and parts[0][1:].isdigit() else None
    for e in (_RAISE if table is None else table):
        want_model, _, tail = e[0].rpartition(".")
        if tail != parts[-1] or (want_model and want_model != model):
            continue
        if len(e) > 2:
            lo, hi = (int(v) for v in e[2].split("-"))
            if blk is None or not lo <= blk <= hi:
                continue
        return int(e[1])
    return 0


def _drop_of(lin, m):
    """Output m's raise drop: PF_PCMM_RAISE_OUT's when it names (lin, m), PF_PCMM_RAISE_HI's for the second half when it
    names lin, else PF_PCMM_RAISE's. A linear split into parts (sana.fold) carries `m_orig` (its outputs' indices in the
    unsplit linear) and `n_out_orig`: the tables keep naming the unsplit outputs."""
    if getattr(lin, "m_orig", None) is not None:
        m = lin.m_orig[m]
    n_out = getattr(lin, "n_out_orig", lin.n_out)
    if _RAISE_OUT:
        hit = _raise_of(lin, [[e[0], e[2], *e[3:]] for e in _RAISE_OUT if int(e[1]) == m])
        if hit:
            return hit
    if _RAISE_HI and m >= n_out // 2:
        hi = _raise_of(lin, _RAISE_HI)
        if hi:
            return hi
    return _raise_of(lin)


def _phase(bts, name, t0=None):
    bts.sync()
    t = time.perf_counter()
    if name is not None:
        _PHASES[name] = _PHASES.get(name, 0.0) + t - t0
    return t


if _PHASES is not None:
    import atexit
    atexit.register(lambda: print("[pcmm_phases] " + " ".join(f"{k}={v:.2f}s" for k, v in _PHASES.items()), flush=True))


def engine(rt, t=None):
    """The runtime's PCMM engine for t token lanes (made on first use)."""
    t = int(t or rt.dims.t)
    engines = rt.__dict__.setdefault("_pcmm_engines", {})
    if t not in engines:
        engines[t] = Pcmm(rt.ops, t)
    rt.pcmm = engines[t]
    return engines[t]


def run(rt, xs, lin, prepped=False):
    """lin on the dense blocks xs through the runtime's PCMM engine (`prepped`: xs are `prep`'s outputs)."""
    return engine(rt, lin.t).apply(xs, lin, prepped=prepped)


def prep(rt, xs, t):
    """The blocks as the engine reads them (rotated, refresh-hinted to its entry): for blocks that feed several calls
    (sana.fold's split linears), so each is hinted once."""
    return engine(rt, t).prep(xs)


def hint_entry(rt, x, t):
    """x refresh-hinted to the engine's entry level in place (a ciphertext rotated into several calls' inputs: the
    copies inherit one refresh)."""
    eng = engine(rt, t)
    if eng.cap is None:
        eng.cap = eng._measure_cap(rt.ops.rotate(x, -1))
    rt.ops.bootstrap_hint(x, eng.cap, True)
    eng.fhe.level_hint(x, eng.cap)
    return x


def session_specs(lins, t: int) -> list[tuple]:
    """The Session's PCMM linears (name, t, n_in, n_out, weight planes, w_scale, shift), `t` the runtime's token lanes
    for a linear without its own. PF_PCMM_STAMPS_OUT=<json> also writes each one's stamp round(log2(w_scale 2^shift))
    there: the planner's PLAN_PCMM_STAMPS (`plan.placer.planner.pcmm_prediv_caps`)."""
    specs = [(lin.name, int(lin.t or t), int(lin.n_in), int(lin.n_out), int(lin.Wd.shape[0]), float(lin.w_scale),
              int(lin.shift)) for lin in lins]
    out = os.environ.get("PF_PCMM_STAMPS_OUT")
    if out:
        import json
        stamps = {s[0]: round(math.log2(s[5] * 2.0 ** s[6])) for s in specs}
        with open(out, "w") as f:
            f.write(json.dumps(stamps, indent=1, sort_keys=True) + "\n")
    return specs


def pinned_planes(core, a):
    """`a` (int8 digit planes) copied into pinned host memory; `a` itself when that is unavailable."""
    alloc = getattr(core, "pinned_empty", None)
    a = np.ascontiguousarray(a, dtype=np.int8)
    if alloc is None or a.shape[-1] % 4:
        return a
    out = np.asarray(alloc(int(np.prod(a.shape[:-1])), a.shape[-1] // 4)).view(np.int8).reshape(a.shape)
    out[:] = a
    return out


# ── the op ──────────────────────────────────────────────────────────────────────────────────────────────────────────

class Pcmm:
    """The session's PCMM engine, recorded as rotate(x, -1) + hint/level_hint(cap) per input, one external bootstrap
    per output, rotate(y, 1); the fake computes the exact integer products."""

    def __init__(self, ops, t):
        self.ops, self.t = ops, t
        self.core = ops.core
        self.fhe = ops.fhe
        self.bts = getattr(ops.core, "bts", None)
        self.sh = Shape(t)
        self.keys = None
        self.times = np.zeros(6)
        self.calls = 0
        self.calls_dbg = 0
        self._dbg_seen = set()
        self.keygen_s = self.t_in = self.t_mm = self.t_out = 0.0
        # StC-first entry / landing levels: measured on the GPU, n32 values on the fake (PF_PCMM_CAP / _LAND)
        self.cap = int(os.environ.get("PF_PCMM_CAP", "0")) or None
        self.land = int(os.environ.get("PF_PCMM_LAND", "0")) or None
        if self.bts is None:
            self.cap = self.cap or _N32_CAP
            self.land = self.land or _N32_LAND

    def _ensure_keys(self, dev, moduli_first=None):
        if self.keys is None:
            t0 = time.perf_counter()
            ex = self.bts.export_limbs(self.fhe, dev)
            sk = self.bts.secret_key_coeffs(self.fhe)
            mod = ex["moduli"][:moduli_first] if moduli_first else ex["moduli"]
            self.keys = self.bts.pcmm_keys(make_keys(sk, mod, self.t))
            assert self.keys.channels == self.sh.nch
            self.keygen_s = time.perf_counter() - t0

    def prepare(self, dim):
        """GPU keys from the chain's lowest four moduli; `dim`: model width (for a probe ciphertext)."""
        if self.bts is not None and self.keys is None:
            x = self.ops.encode_token(np.zeros(dim))
            self._ensure_keys(self.bts.device(self.fhe, x), moduli_first=4)

    def _measure_cap(self, x):
        """The deepest level that still reaches the StC-first entry after a pending rescale."""
        ops, bts = self.ops, self.bts
        d = bts.device(self.fhe, x)
        entry = bts.stc_first_entry(d, ops.inf.slots)
        if entry < 0:
            raise RuntimeError("pcmm: the dense route has no StC-first precomputation (FIDESLIB_BTS_STC_FIRST=2)")
        total = ops.level(x) + d.level              # constant on the chain
        return total - entry - ops.unit             # a pending rescale drops a level first

    def prep(self, xs):
        """The inputs as apply reads them: rotated by -1 and refresh-hinted to the StC-first cap."""
        ops = self.ops
        xr = [ops.rotate(x, -1) for x in xs]
        if self.cap is None:
            self.cap = self._measure_cap(xr[0])
        for x in xr:
            ops.bootstrap_hint(x, self.cap, True)
            self.fhe.level_hint(x, self.cap)
        return xr

    def apply(self, xs, lin: PcmmLinear, prepped=False):
        """The n_out outputs of lin on the n_in blocks xs, bias-free; the inputs are left unchanged. `prepped`: xs are
        prep's (shared by several calls: hinted once)."""
        ops = self.ops
        assert len(xs) == lin.n_in
        xr = list(xs) if prepped else self.prep(xs)
        names = [self.fhe.var_name(x) for x in xr]
        levels = [ops.level(x) for x in xr]
        want = None
        if self.bts is not None and os.environ.get("PF_PCMM_VERIFY"):     # the exact products of the decrypted inputs
            want = [_exact(self, [ops.decrypt_slots_complex(x) for x in xr], lin, m) for m in range(lin.n_out)]
        outs = self._device(xr, lin) if self.bts is not None else self._fake(xr, lin)
        if want is not None:
            got = [ops.decrypt_slots_complex(y) for y in outs]
            err = max(float(np.abs(g - w).max()) for g, w in zip(got, want))
            print(f"[pcmm_verify] {lin.name} n_in={lin.n_in} n_out={lin.n_out} shift={lin.shift} "
                  f"max|y|={max(float(np.abs(w).max()) for w in want):.3g} err={err:.3g} "
                  f"level={ops.level(outs[0])} drop={_raise_of(lin)}", flush=True)
        for m, y in enumerate(outs):     # fakecap lands a dropped finish from desc["raise_drop"]
            self.fhe.record_external_bootstrap(y, names, levels, desc=self.desc(lin, m))
        self.calls += 1
        return [ops.rotate(y, 1) for y in outs]

    def desc(self, lin, m):
        """Output m's finish as the graph records it (args.external): what a compiler needs to rebuild the call — the
        linear (its weights / calibration by name), the output index, the input count, the shift and the raise drop."""
        return {"op": "pcmm", "linear": lin.name, "out": int(m), "n_in": int(lin.n_in), "n_out": int(lin.n_out),
                "t": int(self.t), "shift": int(lin.shift), "raise_drop": int(_drop_of(lin, m))}

    def _fake(self, xr, lin):
        from .fake import FakeCt
        t, nch = self.t, self.sh.nch
        inv = np.argsort(self.sh.ch_of_row())
        novec = xr[0].vec.shape[0] <= 1                # fakecap.CapCt.novec: a recorder's twin, the op stream only
        if not novec:
            X = [np.roll(np.asarray(x.vec, dtype=np.complex128), -1).reshape(nch, t) for x in xr]
            Wi = from_planes(lin.Wd)
        outs = []
        for m in range(lin.n_out):
            y = np.zeros(1 if novec else (nch, t), dtype=np.complex128)
            for c in range(0 if novec else lin.n_in):
                blk = Wi[m * nch:(m + 1) * nch, c * nch:(c + 1) * nch].astype(np.float64)[inv[:, None], inv[None, :]]
                y += blk @ X[c]
            o = FakeCt(np.roll(y.reshape(-1) / lin.w_scale, 1), self.land + 2 * _drop_of(lin, m), 1, xr[0].packing)
            if hasattr(xr[0], "ptag"):       # fakecap: outputs reuse the input handles (spares: input 0)
                o.ptag = xr[m if m < lin.n_in else 0].ptag
            outs.append(o)
        if not novec:
            _record_calib(lin.name, [o.vec for o in outs])
        return outs

    def _device(self, xr, lin):
        cf = os.environ.get("PF_PCMM_CF", "")    # the PCMM refresh's own correction factor (its outputs are band-scaled)
        if not cf:
            return self._device_cf(xr, lin)
        self.bts.set_correction_factor(self.fhe, int(cf))
        try:
            return self._device_cf(xr, lin)
        finally:
            self.bts.set_correction_factor(self.fhe, -1)

    def _finish_interleaved(self, ds, sts, shift):
        _finish_interleaved_impl(self.bts, ds, sts, shift)

    def _device_cf(self, xr, lin):
        ops, bts, S = self.ops, self.bts, self.ops.inf.slots
        stamp = lin.w_scale * (1 << lin.shift)
        if MM_SYNC:
            bts.sync()
        t0 = time.perf_counter()
        devs, outs, out_devs, states = [], [], [], []
        spare = []
        drop = _raise_of(lin)
        drops = [_drop_of(lin, m) for m in range(lin.n_out)]
        mixed = any(v != drop for v in drops)

        def fin_state(d, dr=drop):        # the finish's state, from the route's raise variant under a drop
            if not dr:
                return bts.begin(d, S, False, True)
            old = bts.raise_scope(self.fhe, dr)
            try:
                return bts.begin(d, S, False, True)
            finally:
                bts.raise_scope(self.fhe, old)
        probe = _PROBE and lin.name == "b0.out" and not getattr(self, "_probed", False)
        if probe:
            bts.sync()
            pre = [ops.decrypt_slots_complex(x) for x in xr]
        for x in xr:
            d = bts.device(self.fhe, x)
            st = bts.begin(d, S, False, True)
            dm = drops[min(len(outs), lin.n_out - 1)]
            stf = fin_state(d, dm) if dm else st
            if not spare and lin.n_out > lin.n_in:   # the spare outputs' states, taken at the input level
                spare = [fin_state(d, drops[m]) for m in range(lin.n_in, lin.n_out)]
            if not st.stc_first:
                raise RuntimeError("pcmm: the dense route is not StC-first (FIDESLIB_BTS_STC_FIRST=2)")
            bts.scale_noise_factor(d, stamp)
            bts.stc_first_input(d, st, True)
            if _DBG and lin.name not in self._dbg_seen:
                bts.sync()
                v = np.asarray(self.ops.decrypt_slots(x))
                print(f"[pcmm_dbg] {lin.name} in{len(devs)} after stc: nf {bts.noise_factor(d):.6e} lvl {d.level} "
                      f"mean|v| {np.abs(v).mean():.6e} v0 {v[0]:.6e} v5 {v[5]:.6e}", flush=True)
            devs.append(d)
            if len(outs) < lin.n_out:
                outs.append(x)
                out_devs.append(d)
                states.append(stf)
        if probe:
            self._probed = True
            bts.sync()
            np.savez(os.path.join(_PROBE, "pcmm_out_in.npz"), pre=np.array(pre),
                     post=np.array([ops.decrypt_slots_complex(x) for x in xr]),
                     nf=np.array([bts.noise_factor(d) for d in devs]), level=np.array([d.level for d in devs]),
                     stamp=stamp, w_scale=lin.w_scale)
        if MM_SYNC:
            bts.sync()
        t1 = time.perf_counter()
        self.t_in += t1 - t0
        self._ensure_keys(devs[0])
        t1 = time.perf_counter()
        nf_out = bts.noise_factor(devs[0]) / lin.w_scale
        while len(outs) < lin.n_out:                            # spare outputs: clones of a split-level input
            y = bts.clone(outs[0])
            outs.append(y)
            out_devs.append(bts.device(self.fhe, y))
            states.append(spare.pop(0))
        # outputs overwrite inputs only after every input is consumed (pcmmMulti's contract)
        tm = bts.pcmm_multi_planes(devs, out_devs[:lin.n_out], self.keys, lin.Wd, nf_out)
        if _DBG and lin.name not in self._dbg_seen:
            self._dbg_x = outs[0]
        self.times += np.asarray(tm)
        t2 = time.perf_counter()
        self.t_mm += t2 - t1
        ph = _PHASES is not None
        if mixed and _BATCH > 1 and _BATCH_DROPS:    # the outputs of each drop batched, under that drop's variant
            for dv in dict.fromkeys(drops[:lin.n_out]):
                idx = [m for m in range(lin.n_out) if drops[m] == dv]
                old_drop = bts.raise_scope(self.fhe, dv)
                try:
                    _finish_batched(bts, [out_devs[m] for m in idx], [states[m] for m in idx], lin.shift, ph)
                finally:
                    bts.raise_scope(self.fhe, old_drop)
        elif mixed:                    # PF_PCMM_RAISE_HI: each output's finish under its own raise variant
            for m in range(lin.n_out):
                old_drop = bts.raise_scope(self.fhe, drops[m])
                try:
                    self._finish_one(out_devs[m], states[m], lin, ph, m)
                finally:
                    bts.raise_scope(self.fhe, old_drop)
        else:
            old_drop = bts.raise_scope(self.fhe, drop) if drop else None
            try:
                self._finish_all(out_devs, states, lin, ph)
            finally:
                if drop:
                    bts.raise_scope(self.fhe, old_drop)
        if MM_SYNC:
            bts.sync()
        self.t_out += time.perf_counter() - t2
        if self.land is None and not drop:
            self.land = ops.level(outs[0])
        if _DBG and lin.name not in self._dbg_seen:
            self._dbg_seen.add(lin.name)
            bts.sync()
            v = np.asarray(self.ops.decrypt_slots(outs[0]))
            print(f"[pcmm_dbg] {lin.name} out0: nf {bts.noise_factor(out_devs[0]):.6e} mean|v| {np.abs(v).mean():.6e} "
                  f"v0 {v[0]:.6e} v5 {v[5]:.6e}", flush=True)
        return outs[:lin.n_out]

    def _finish_all(self, out_devs, states, lin, ph):
        bts = self.bts
        if _BATCH > 1:
            _finish_batched(bts, out_devs[:lin.n_out], states[:lin.n_out], lin.shift, ph)
            return
        if _INTERLEAVE > 1 and not ph:
            self._finish_interleaved(out_devs[:lin.n_out], states[:lin.n_out], lin.shift)
        for m in (range(0) if _INTERLEAVE > 1 and not ph else range(lin.n_out)):
            self._finish_one(out_devs[m], states[m], lin, ph, m)

    def _finish_one(self, d, st, lin, ph, m=0):
        if _LANES:
            old = self.bts.ks_lane(m % _LANES)
            try:
                self._finish_one_lane(d, st, lin, ph)
            finally:
                self.bts.ks_lane(old)
        else:
            self._finish_one_lane(d, st, lin, ph)

    def _finish_one_lane(self, d, st, lin, ph):
        bts = self.bts
        x = getattr(self, "_dbg_x", None)
        if x is not None:
            self._dbg_x = None

            def fp(tag):
                bts.sync()
                v = np.asarray(self.ops.decrypt_slots(x))
                print(f"[pcmm_dbg] finish {tag:8s} nf {bts.noise_factor(d):.6e} lvl {d.level} mean|v| "
                      f"{np.abs(v).mean():.6e} v0 {v[0]:.6e}", flush=True)
            fp("in")
            bts.mod_raise(d, st)
            fp("raise")
            bts.fold(d, st)
            for k in range(st.n_cts):
                bts.cts_stage(d, st, k)
                fp(f"cts{k}")
            bts.eval_mod(d, st)
            fp("evalmod")
            bts.stc_first_output(d, st)
            fp("stc_out")
            if lin.shift:
                bts.mult_int(d, 1 << lin.shift)
            return
        if FINISH_GRAPH and not ph:
            bts.finish_stc_first(d, st, 1 << lin.shift if lin.shift else 1)
            return
        tp = _phase(bts, None) if ph else None
        bts.mod_raise(d, st)
        tp = _phase(bts, "raise", tp) if ph else None
        bts.fold(d, st)
        tp = _phase(bts, "fold", tp) if ph else None
        for k in range(st.n_cts):
            bts.cts_stage(d, st, k)
            tp = _phase(bts, f"cts{k}", tp) if ph else None
        bts.eval_mod(d, st)
        tp = _phase(bts, "evalmod", tp) if ph else None
        bts.stc_first_output(d, st)
        tp = _phase(bts, "stc_out", tp) if ph else None
        if lin.shift:
            bts.mult_int(d, 1 << lin.shift)


def _finish_batched(bts, ds, sts, shift, ph):
    """PF_PCMM_BATCH: groups of K finishes, the CtS stages batched across the group."""
    for g in range(0, len(ds), _BATCH):
        dg, sg = ds[g:g + _BATCH], sts[g:g + _BATCH]
        tp = _phase(bts, None) if ph else None
        for d, st in zip(dg, sg):
            bts.mod_raise(d, st)
            bts.fold(d, st)
        tp = _phase(bts, "raise+fold", tp) if ph else None
        for k in range(max(st.n_cts for st in sg)):
            if len(dg) > 1:
                bts.cts_stage_batch(dg, sg, k)
            else:
                bts.cts_stage(dg[0], sg[0], k)
        tp = _phase(bts, "cts", tp) if ph else None
        for d, st in zip(dg, sg):
            bts.eval_mod(d, st)
            bts.stc_first_output(d, st)
            if shift:
                bts.mult_int(d, 1 << shift)
        tp = _phase(bts, "evalmod+out", tp) if ph else None


def _finish_interleaved_impl(bts, ds, sts, shift):
    """The outputs' finishes stage-major in groups of PF_PCMM_INTERLEAVE: independent chains issued side by side."""
    for g in range(0, len(ds), _INTERLEAVE):
        grp = list(zip(ds[g:g + _INTERLEAVE], sts[g:g + _INTERLEAVE]))
        for d, st in grp:
            bts.mod_raise(d, st)
        for d, st in grp:
            bts.fold(d, st)
        for k in range(max(st.n_cts for _, st in grp)):
            for d, st in grp:
                if k < st.n_cts:
                    bts.cts_stage(d, st, k)
        for d, st in grp:
            bts.eval_mod(d, st)
        for d, st in grp:
            bts.stc_first_output(d, st)
            if shift:
                bts.mult_int(d, 1 << shift)


def _exact(pc, xs, lin, m):
    """Output block m of lin on the slot vectors xs (the split point's right-shifted layout)."""
    t, nch = pc.t, pc.sh.nch
    inv = np.argsort(pc.sh.ch_of_row())
    Wi = from_planes(lin.Wd)
    y = np.zeros((nch, t), dtype=np.complex128)
    for c, x in enumerate(xs):
        blk = Wi[m * nch:(m + 1) * nch, c * nch:(c + 1) * nch].astype(np.float64)[inv[:, None], inv[None, :]]
        y += blk @ np.roll(np.asarray(x, dtype=np.complex128), -1).reshape(nch, t)
    return np.roll(y.reshape(-1) / lin.w_scale, 1)


# the fake's cap / landing (n32 chain, FIDESLIB_BTS_STC_FIRST=2)
_N32_CAP = 44
_N32_LAND = 26


def rot_steps():
    """Rotations the op needs."""
    return {1, (1 << 15) - 1}


def enabled():
    return os.environ.get("PF_LINEAR", "") == "pcmm"
