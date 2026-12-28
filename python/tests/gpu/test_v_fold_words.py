"""KV_V_FOLD on real ciphertexts, Llama-3.1-8B's shapes on its decode chain: the real push with the switch off and on, from the
same refreshed payloads (the refresh itself is skipped: both arms start behind it, with its rescale paid or pending, CASES),
then every stored residue of the folded V state against the sum of the two unfolded buckets it replaces; and the prefill
hand-off (handoff.to_decode_cache) of the same encrypted chunks with the switch off and on, its buckets and the P.V read of
the handed cache. On the host device (PERSEUS_DEVICE=cpu: the GPU kernels' words), the pushes and the hand-offs each in a
process of their own (49 GB at the peak; the sessions' memory adds up within one):

    PERSEUS_DEVICE=cpu python -m pytest -m gpu -s python/tests/gpu/test_v_fold_words.py -k test_words
    PERSEUS_DEVICE=cpu python -m pytest -m gpu -s python/tests/gpu/test_v_fold_words.py -k handoff
"""
import os
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.gpu
_pc = pytest.importorskip("perseus._pc")
# the V positions pushed: both ends of a lane group, the fold's wrap (group 31 -> 32) and the last key
POS = tuple(int(x) for x in os.environ.get("VFOLD_POS", "0,1,7,8,255,256,300,511").split(","))


LEVEL = 42      # the V state level of the shipped plan (driver.v_state_levels: block 1-30's P.V product at 44, deg 2)
PLAN = str(Path(__file__).resolve().parents[3] / "bootstrap_placements/llama31_8b_decode_ctx512_w512_kdiag_norm14_argmax")


# the push's V at the doubling (push._vfold_in): (KV_LANES, kv.v_level, the refresh stand-in pays its landing's rescale)
#   realized    no rescale pending, as behind the plan's level_to (driver.v_state_levels)
#   pending     KV_LANES with no V level (KV_V_LEVEL=0): the refresh lands with its rescale pending (apply_plan: a deliberate
#               refresh is not realized)
#   eager       KV_LANES and a V level on a session without level_to (an unplanned run): pending as well
#   lanes0      KV_LANES=0 (V = conj - P behind the complex refresh, times i): pending, whatever the V level
CASES = {"realized": (True, 0, True), "pending": (True, 0, False), "eager": (True, LEVEL, False), "lanes0": (False, LEVEL, False)}


@pytest.mark.parametrize("case", [c for c in os.environ.get("VFOLD_CASES", ",".join(CASES)).split(",") if c])
def test_words(case, monkeypatch):
    from perseus.impl import attention
    from perseus.impl.layout import Dims
    from perseus.impl.ops import FheOps
    from perseus.impl.rt import Rt
    kvl, v_level, realized = CASES[case]
    for k, v in {"CHAIN_PRESET": "n32sph", "SM_KDIAG": "0", "SM_PERIODIC": "2", "KV_LANES": str(int(kvl))}.items():
        monkeypatch.setenv(k, v)
    d = Dims(32768, 4096, 4096, 32, 32, 16384, 14336)
    keys = _pc.KeySource.generate([s for k in range(1, d.t) for s in (k, -k)], groups=[], seed=3)
    from perseus.config import plan_runtime
    cfg = plan_runtime(PLAN)
    sess = _pc.Session(cfg, keys, pool=200, pt_slots=80, debug_refresh=True).complete_setup()
    fhe = sess.fhe
    rt = Rt(FheOps(fhe, _pc, fhe.unit), d)
    ops = rt.ops
    ops.sm_periodic = ops.sm_periodic_general = True
    ops.kv_lanes = kvl
    seen = []

    def refresh(ct):
        # where the refresh would land, at a low level: its rescale paid or, as a deliberate refresh leaves it, pending
        # (the payload enters one unit above LEVEL then: drop_to_level would pay the rescale)
        if realized:
            fhe.realize(ct)
            fhe.drop_to_level(ct, LEVEL)
        seen.append((int(ct.level), int(ct.noise_deg)))
        return ct
    monkeypatch.setattr(ops, "bootstrap_real", refresh)
    monkeypatch.setattr(ops, "bootstrap", refresh)
    rng = np.random.default_rng(5)
    kvs = {}
    for fold in (0, 64):
        kvs[fold] = attention.ComplexKVCache(d.d_head, fold=fold)
        kvs[fold].v_level = v_level
    for n in POS:
        # KV_LANES: the push's lane mask leaves the payload's rescale pending; without, the linear output enters so
        X = fhe.encrypt(np.repeat(rng.standard_normal(d.hid), d.t) + 1j * np.repeat(rng.standard_normal(d.hid), d.t),
                        22 if realized else LEVEL - fhe.unit, 1 if kvl else 2)
        for kv in kvs.values():
            kv.v_count = n
            attention.cache_kv_push_packed_complex(rt, kv, ops.copy(X))
    assert set(seen) == {(LEVEL, 1) if realized else (LEVEL - fhe.unit, 2)}, seen
    a, b = kvs[0].v_buckets, kvs[64].v_buckets
    assert (len(a), len(b)) == (64, 32)
    words, bad, diff = 0, [], 0.0
    for j in range(32):
        s = ops.add(a[j], a[j + 32])
        w, g = fhe.export_limbs(s), fhe.export_limbs(b[j])
        for k in ("level", "noise_level", "noise_factor", "moduli"):
            assert w[k] == g[k], (j, k, w[k], g[k])
        for c in ("c0", "c1"):
            if not np.array_equal(g[c], w[c]):
                bad.append((j, c, int((g[c] != w[c]).sum())))
            words += g[c].size
            assert g[c].any()
        if bad and j == bad[0][0]:
            diff = float(np.abs(ops.decrypt_slots_complex(b[j]) - ops.decrypt_slots_complex(s)).max())
    print(f"\n[v-fold {case}] {len(POS)} keys at {POS}, V at level {seen[0][0]} deg {seen[0][1]} behind the refresh: {words} residues of 32 buckets, "
          f"level {g['level']} deg {g['noise_level']}, {g['c0'].shape[0]} limbs; {len(bad)} parts differ {bad[:3]}"
          + (f", max |decrypted difference| {diff:.3g}" if bad else ""))
    sess.close()
    assert not bad, bad


HO_LEVEL = 36       # where the sources enter (the plans' SRC_LEVEL)


def _bases(T):
    """The paged prefill's chunk starts (page 0: positions 1 .. 127, page p: 128 p .. 128 p + 127; two chunks a page)."""
    out, p = [], 0
    while True:
        b = 1 if p == 0 else 128 * p
        if b > T:
            return out
        out.append(b)
        if b + 64 <= T:
            out.append(b + 64)
        p += 1


@pytest.mark.parametrize("T", [int(x) for x in os.environ.get("VFOLD_HO_T", "20,300").split(",")])
def test_handoff_words(T, monkeypatch):
    """handoff.to_decode_cache on real ciphertexts: the same encrypted prefill chunks (positions 1 .. T, paged) handed with
    KV_V_FOLD off and on, over the hand-off's own rotation keys. Every residue of a summed bucket is the sum of the
    buckets it replaces, at the same level, degree and scale; the buckets decrypt to the plain hand-off's; and P.V of the
    handed cache (complex_softmax_v: period 4 at 21 keys, the full period 64 at 301) has the same residues on both sides."""
    from perseus.config import plan_runtime
    from perseus.decoder.prefix import PlainOps, expanded_heads
    from perseus.decoder.run_handoff import handoff_keys
    from perseus.impl import attention
    from perseus.impl.handoff import to_decode_cache
    from perseus.impl.layout import Dims
    from perseus.impl.ops import FheOps
    from perseus.impl.rt import Rt
    for k, v in {"CHAIN_PRESET": "n32sph", "SM_KDIAG": "0", "SM_PERIODIC": "2", "KV_LANES": "1"}.items():
        monkeypatch.setenv(k, v)
    d, (H, HKV, DH) = Dims(32768, 4096, 4096, 32, 32, 16384, 14336), (32, 8, 128)
    n, t, tH = T + 1, d.t, d.tH
    ng, bases = -(-n // t), _bases(T)
    rng = np.random.default_rng(T)
    Vf = rng.standard_normal((n, HKV, DH))

    def src(b, c):              # KV block b's chunk c: positions bases[c] + lane, KV heads 4 b + m at slots 64 m + lane
        x = np.zeros(d.N)
        for lane in range(64):
            q = bases[c] + lane
            if q > T or (c + 1 < len(bases) and q >= bases[c + 1]):
                break
            for m in range(4):
                x[np.arange(DH) * tH + 64 * m + lane] = Vf[q, 4 * b + m]
        return x
    plain = [[src(b, c) for c in range(len(bases))] for b in range(2)]
    bos = np.zeros(d.N)
    bos[np.arange(d.hid) * t] = expanded_heads(Vf[0].ravel(), H, HKV, DH)
    # the hand-off's keys (run_handoff), and what the read takes: the pair and class rotations of the scores, the lane ladder
    gp = 1 << (ng - 1).bit_length()
    ho = set(handoff_keys(d))
    steps = ho | {tH} | {r * tH for r in range(2, gp, 2)} | {1 << k for k in range(t.bit_length() - 1)}
    keys = _pc.KeySource.generate(sorted(steps), groups=[], seed=3)
    sess = _pc.Session(plan_runtime(PLAN), keys, pool=400, pt_slots=80, debug_refresh=True).complete_setup()
    fhe = sess.fhe
    rt = Rt(FheOps(fhe, _pc, fhe.unit), d)
    ops = rt.ops
    ops.sm_periodic = ops.sm_periodic_general = ops.kv_lanes = True
    S = [[fhe.encrypt(x.astype(np.complex128), HO_LEVEL, 1) for x in ch] for ch in plain]
    # scores of period gp: group g's lanes in every block b with b % gp == g
    p = rng.random((gp, tH)) * (np.arange(gp * t).reshape(gp, 1, t) < n).repeat(H, 1).reshape(gp, tH)
    probs = np.tile(p.ravel(), d.N // (gp * tH))
    P_ct = fhe.encrypt(probs.astype(np.complex128), HO_LEVEL + 6, 1)
    kvs, pv, want = {}, {}, {}
    for fold in (0, 64):
        monkeypatch.setenv("KV_V_FOLD", str(fold))
        kvs[fold] = to_decode_cache(rt, S, S, T, bos, bos, keys=ho, bases=bases)
        assert kvs[fold].v_fold == fold and kvs[fold].v_count == n
        pv[fold] = attention.complex_softmax_v(rt, kvs[fold], ops.copy(P_ct))
        want[fold] = to_decode_cache(Rt(PlainOps(), d), plain, plain, T, bos, bos, bases=bases).v_buckets
    a, b = kvs[0].v_buckets, kvs[64].v_buckets
    assert (len(a), len(b)) == (64, 32)
    words, bad, err, off = 0, [], 0.0, 0.0
    for j in range(32):
        w, g = fhe.export_limbs(ops.add(a[j], a[j + 32])), fhe.export_limbs(b[j])
        for k in ("level", "noise_level", "noise_factor", "moduli"):
            assert w[k] == g[k], (j, k, w[k], g[k])
        for c in ("c0", "c1"):
            if not np.array_equal(g[c], w[c]):
                bad.append((j, c, int((g[c] != w[c]).sum())))
            words += g[c].size
            assert g[c].any()
        z = ops.decrypt_slots_complex(b[j])
        err = max(err, float(np.abs(z - want[64][j]).max()))
        off = max(off, float(np.abs(ops.decrypt_slots_complex(a[j]) + ops.decrypt_slots_complex(a[j + 32]) - want[64][j]).max()))
        assert np.allclose(want[64][j], want[0][j] + want[0][j + 32], atol=1e-12)
    print(f"\n[v-fold hand-off] T = {T} ({n} keys, {ng} groups, {len(bases)} chunks): {words} residues of 32 summed buckets, "
          f"level {g['level']} deg {g['noise_level']}, {g['c0'].shape[0]} limbs; {len(bad)} parts differ {bad[:4]}; "
          f"max |decrypted - plain| {err:.3g} (switch off: {off:.3g})")
    assert err < 1e-5 and err <= 1.5 * off, (err, off)
    assert not bad, bad
    w, g = fhe.export_limbs(pv[0]), fhe.export_limbs(pv[64])
    za, zb = ops.decrypt_slots_complex(pv[0]), ops.decrypt_slots_complex(pv[64])
    same = all(np.array_equal(g[c], w[c]) for c in ("c0", "c1"))
    print(f"[v-fold hand-off] P.V at period {gp}: residues {'equal' if same else 'DIFFER'}, max |fold - off| "
          f"{np.abs(za - zb).max():.3g} of max |P.V| {np.abs(za).max():.3g}, level {g['level']} deg {g['noise_level']}")
    assert np.abs(za).max() > 1e-3 and (w["level"], w["noise_level"]) == (g["level"], g["noise_level"])
    assert same
    sess.close()
