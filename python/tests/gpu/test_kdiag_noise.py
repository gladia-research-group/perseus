"""The diagonal K cache (SM_KDIAG=64) against the K buckets on real ciphertexts, Llama-3.1-8B's shapes on its decode chain:
KEYS pushes (one encrypted key each, with a refresh-sized error on every slot, masked to its lane as the K / V push does), then
q.K^T; both layouts' scores against the exact ones. Eager ops, no refresh. On the host device (PERSEUS_DEVICE=cpu) it is slow:
KDIAG_KEYS=64 there. Prints the scores' errors. KDIAG_EPS=0: the layouts' own error alone.

    KDIAG_KEYS=500 python -m pytest -m gpu -s python/tests/gpu/test_kdiag_noise.py
"""
import os
import time

import numpy as np
import pytest

pytestmark = pytest.mark.gpu
_pc = pytest.importorskip("perseus._pc")


def _scores(diag, n_keys, eps, monkeypatch, seed=7):
    from perseus.impl import attention
    from perseus.impl.layout import Dims, lane_vec, real_head_tok0_mask
    from perseus.impl.ops import FheOps
    from perseus.impl.rt import Rt
    d = Dims(32768, 4096, 4096, 32, 32, 16384, 14336)
    for k, v in {"SM_KDIAG": "64" if diag else "0", "SM_PERIODIC": "2", "KV_LANES": "1", "LADDER_RADIX_BITS": "3"}.items():
        monkeypatch.setenv(k, v)
    steps = {2 * a * d.tH for a in range(1, 8)} | {a * d.tH for a in range(1, 8)} | {8 * a * d.tH for a in range(1, 8)} | {64 * d.tH, 4 * 8 * d.tH, d.N // 2} | {-k for k in range(1, d.t)}
    t0 = time.time()
    keys = _pc.KeySource.generate(sorted(steps), groups=[[2 * a * d.tH for a in range(1, 8)], [a * d.tH for a in range(1, 8)], [8 * a * d.tH for a in range(1, 8)]], seed=3)
    sess = _pc.Session(_pc.Config.preset("n32_llama_decode"), keys, pool=160, pt_slots=160, debug_refresh=True).complete_setup()
    fhe = sess.fhe
    rt = Rt(FheOps(fhe, _pc, fhe.unit), d)
    ops = rt.ops
    ops.sm_periodic = ops.sm_periodic_general = ops.kv_lanes = True
    print(f"\n[kdiag] {'diagonal' if diag else 'buckets '}: session {time.time() - t0:.0f} s", flush=True)
    rng, tok0 = np.random.default_rng(seed), real_head_tok0_mask(d)
    kv, ks = attention.ComplexKVCache(d.d_head), []
    rope = attention.Rope(10000.0 ** (-np.arange(d.d_head // 2) / (d.d_head // 2)))

    def roped(k, p):                  # RoPE on the head-interleaved features, as rope_mask applies it
        c, sn = (np.repeat(v, d.H) for v in rope.lane_cs(d, p))
        return k * c + np.roll(k, -d.hid // 2) * sn
    t0 = time.time()
    for n in range(n_keys):
        k = rng.standard_normal(d.hid) * 0.5
        ks.append(k)
        X = fhe.encrypt(lane_vec(k, d.N, d.t) + eps * rng.standard_normal(d.N), 22, 1)      # the refreshed payload
        K = ops.rotate(attention.rope_mask(rt, X, "t.tok0", lambda: tok0, rope, n), -(n % d.t))
        by_diag = attention.kdiag_at(rt, n + 1)
        if by_diag:
            attention._kdiag_push(rt, kv, K, by_diag)
        elif n % d.t == 0:
            kv.k_pend.append(ops.copy(K))
        else:
            ops.inplace_add(kv.k_pend[-1], K)
        kv.k_count += 1
        if not by_diag:
            attention._pack_k_pair(ops, kv, d)
        if n in (0, 7, 63):
            print(f"[kdiag] {n + 1} keys in {time.time() - t0:.1f} s", flush=True)
    q = rng.standard_normal(d.hid) * 0.5
    qct = fhe.encrypt(np.repeat(q, d.t) + eps * rng.standard_normal(d.N), 24, 1)
    t0 = time.time()
    s = attention.complex_qkt(rt, kv, qct, 1.0, prepared=True)
    fhe.device_sync()
    print(f"[kdiag] q.K^T {time.time() - t0:.2f} s, level {s.level}", flush=True)
    got = np.asarray(fhe.decrypt_slots_complex(s))
    # exact: head h's score of key m at lane m % t of every block b % Gp == m // t
    Q, per = q.reshape(d.d_head, d.H), attention.sm_periodic(rt, n_keys)
    want = np.zeros((d.N // d.tH, d.H, d.t))
    for m, k in enumerate(ks):
        want[np.arange(d.N // d.tH) % per == m // d.t, :, m % d.t] = (Q * roped(k, m).reshape(d.d_head, d.H)).sum(0) / np.sqrt(d.d_head)
    sess.close()
    return got, want.reshape(-1)


def test_noise(monkeypatch):
    n, eps = int(os.environ.get("KDIAG_KEYS", "500")), float(os.environ.get("KDIAG_EPS", "1e-6"))
    e = {}
    for diag in (False, True):
        got, want = _scores(diag, n, eps, monkeypatch)
        on = want != 0
        r = got.real - want
        e[diag] = r.std()
        print(f"[kdiag] {'diagonal' if diag else 'buckets '} {n} keys, refresh error {eps:g}: scores up to {np.abs(want).max():.2f}, "
              f"error rms {r[on].std():.3e} max {np.abs(r[on]).max():.3e}; empty slots max {np.abs(r[~on]).max() if (~on).any() else 0:.3e}; "
              f"imaginary max {np.abs(got.imag).max():.3e}", flush=True)
    # with a refresh-sized error on the pushed keys the layouts lose the same bits; without one, the layout's own error
    # stays far below it (the scores' scale rides the query, so the sum's own rounding is not scaled down with it)
    if eps >= 1e-7:
        assert e[True] < 1.01 * e[False]
    else:
        assert e[True] < 1e-9
