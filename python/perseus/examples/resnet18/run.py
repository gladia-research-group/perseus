"""ResNet-18 / ImageNet 224 x 224 encrypted inference, gated against the float64 model (top-1, agreement, logit error).

    python -m perseus.examples.resnet18.run --sim --n 1000            # float64 torch with the approximate ReLU / pool
    python -m perseus.examples.resnet18.run --mirror --n 2            # the op stream on plaintext slots (NumpyOps)
    python -m perseus.examples.resnet18.run --fake --n 1 --capture graphs/resnet18_imagenet --set ...   (CPU twin)
    python -m perseus.examples.resnet18.run --graphs --n 16           # GPU, the default plan
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time

import numpy as np

from perseus.settings import switch

DEFAULT_CONFIGS = "configs/model/approximation/resnet18_imagenet/configs.json"
DEFAULT_PLAN = "bootstrap_placements/resnet18_imagenet"


def _net(a, sd, act):
    from .model import ResNet18
    stream = () if a.stream in ("", "none") else "all" if a.stream == "all" else tuple(a.stream.split(","))
    return ResNet18(sd, act, scales=a.scales, one_stage=True, cplx=not a.real, stream=stream, conv_step=a.conv_step,
                    lp=getattr(a, "lp", None), fold=a.fold, dead=getattr(a, "dead", ()),
                    pool_late=a.pool_late, head_copies=a.head_copies)


def _mirror(a, sd, act, x, y, ref):
    from perseus.impl.ops import NumpyOps
    m = _net(a, sd, act)
    ops = NumpyOps()
    out = []
    for i, xi in enumerate(x):
        t0 = time.time()
        out.append(m.logits(m.forward(ops, m.encode(xi))))
        print(f"[resnet18] mirror image {i}: {time.time() - t0:.1f}s ours {out[-1].argmax()} ref {ref[i].argmax()} "
              f"max|dlogit| {np.abs(out[-1] - ref[i]).max():.3g}", flush=True)
    return np.stack(out)


def _impl(a):
    from .impl import Resnet18Impl
    Resnet18Impl.input_level = a.input_level
    return Resnet18Impl


def _fake(a, sd, act, x, y, ref):
    from perseus.examples.resnet.run import _twin
    net = _net(a, sd, act)
    model = _twin(a, net, _impl(a))
    lgs = []
    for i, xi in enumerate(x[:1] if a.capture else x):
        t0 = time.time()
        xs, _, _ = model.prefill(xi)
        lgs.append(model.logits(xs))
        print(f"[resnet18] twin image {i}: {time.time() - t0:.1f}s ours {lgs[-1].argmax()} ref {ref[i].argmax()} "
              f"max|dlogit| {np.abs(lgs[-1] - ref[i]).max():.3g}", flush=True)
    if a.capture:
        print(f"[resnet18] captured {model.n_layers} stages -> {a.capture}", flush=True)
    return np.stack(lgs + [ref[i] for i in range(len(lgs), len(x))])


def _rot_keys(man):
    """[(step, shape)] of a key manifest's rotation keys."""
    return [(int(k["step"]), k["shape"]) for k in man["keys"] if k.get("role") == "rot"]


def _full_band_steps(man, low_band):
    """The rotation steps whose manifest keys are not banded at `low_band` (the refresh routes' steps)."""
    return {s % (1 << 15) for s, sh in _rot_keys(man) if sh.get("q_top") not in (low_band,)}


def _rot_tops(progs, cfg):
    """{step mod N/2: (top, level, deg)} of the rotation by it that reads the highest top limb, over the compiled
    programs (the session's chain)."""
    t = {}
    for p in progs:
        for k, v in p.rot_tops(cfg).items():
            s = int(k) % (1 << 15)
            t[s] = max(t.get(s, (0, 0, 0)), tuple(int(x) for x in v))
    return t


def _key_report(man):
    """Switching-key count and bytes by role (2 x digits x (rows + specials) x N words of 4 bytes)."""
    tot, n_rot, rot_b = 0, 0, 0
    for k in man["keys"]:
        sh = k["shape"]
        b = 2 * int(sh["ndig"]) * (int(sh["nq"]) + int(sh["kp"])) * (1 << 16) * 4
        tot += b
        if k.get("role") == "rot":
            n_rot += 1
            rot_b += b
    return f"{len(man['keys'])} switching keys {tot / 2 ** 30:.2f} GiB (rotations {n_rot}: {rot_b / 2 ** 30:.2f} GiB)"


def _planned(a, sd, act, x, y, ref):
    from perseus import _pc
    from perseus.runner.planned import plan_config
    from .impl import Resnet18Planned
    from perseus.examples.resnet.run import _twin
    net = _net(a, sd, act)
    model = _twin(a, net, _impl(a))
    cfg = plan_config(a.plan, graphs=a.graphs)
    kw = {}
    if a.low_band:      # the conv / pool rotations run at or below `low_band`: their keys banded there
        kw = dict(low_steps=[int(s) for s in net.rotations()], low_band=a.low_band)
    keys = _pc.KeySource.generate([int(s) for s in net.rotations()] if kw else [], conj=True, layout=a.key_layout, **kw)
    work = a.work_dir or os.path.join(switch("PC_WORK_DIR", "/tmp"), f"resnet18_{os.getpid()}")
    run = Resnet18Planned(model, a.plan, cfg, keys, work_dir=work, pt_rows=a.pt_rows, pool=a.pool,
                        log=lambda m: print(m, flush=True))
    t0 = time.time()
    run.prepare(x[0])
    progs = [run.progs[lab] for lab in run.labels]
    print(f"[resnet18] compiled {len(progs)} stages: record {run.record_s:.1f}s compile {run.compile_s:.1f}s; "
          f"{sum(p.n_bootstraps for p in progs)} bootstraps, registers {run.n_regs}; ops {sum(p.n_ops for p in progs)} "
          f"launches {sum(p.n_launches for p in progs)}", flush=True)
    steps = {int(s) % (1 << 15) for p in progs for s in p.rot_steps()} - {0}
    mine = {int(s) % (1 << 15) for s in net.rotations()}
    print(f"[resnet18] program rotation steps {len(steps)} ({len(steps - mine)} outside the model's: "
          f"{sorted(steps - mine)[:12]}; {len(mine - steps)} model steps unused)", flush=True)
    if a.low_band:      # the refresh routes' own steps stay full-band (their keys share the group)
        man = json.loads(_pc.Session.key_manifest(cfg, keys, programs=progs))
        full = _full_band_steps(man, a.low_band)
        for grp in net.rotation_groups():   # a hoisted group with a full-band step stays full-band whole (one digit
            if grp & full:                  # layout per group)
                full |= grp
        # the band: the highest limb a banded step's rotation reads in the compiled programs (at least --low-band)
        tops = {s: t for s, t in _rot_tops(progs, cfg).items() if s not in full}
        need, at = max(((t[0], (s, t[1], t[2])) for s, t in tops.items()), default=(0, None))
        band = max(a.low_band, need)
        print(f"[resnet18] banded rotations read up to limb {need} (step, level, deg {at}; tops "
              f"{sorted(collections.Counter(t[0] for t in tops.values()).items())}): keys banded at {band}", flush=True)
        if full or band != a.low_band:
            low = [int(s) for s in net.rotations() if int(s) % (1 << 15) not in full]
            run.keys = keys = _pc.KeySource.generate([int(s) for s in net.rotations()], conj=True, layout=a.key_layout,
                                                     low_steps=low, low_band=band)
            man = json.loads(_pc.Session.key_manifest(cfg, keys, programs=progs))
        a.low_band = band
        print(f"[resnet18] keys: {len(full)} model steps shared with the refresh routes (full band), "
              f"{_key_report(man)}", flush=True)
    if a.compile_only:
        return None
    run.setup(x[0])
    print(f"[resnet18] planned setup {time.time() - t0:.1f}s; device free {run.fhe.mem_info()[0] / 2 ** 30:.2f} GB",
          flush=True)
    if a.eager_ab and a.graphs:      # the same images eager first (same session): replay vs eager issue
        run.sess.set_graphs(False)
        ew = []
        for xi in x[:4]:
            vals = run.input_values(xi)
            t0 = time.time()
            run.run(vals=vals)
            run.fhe.device_sync()
            ew.append(time.time() - t0)
        run.sess.set_graphs(True)
        print(f"[resnet18] eager s/image median {np.median(ew):.3f} (walls {' '.join(f'{w:.3f}' for w in ew)})",
              flush=True)
    lgs, walls, encs, decs, srv = [], [], [], [], []
    try:
        ntt_gb = cfg["exec.coeff_ntt_gb"] if run.bank is not None else None
    except (KeyError, ValueError):
        ntt_gb = None
    for i, xi in enumerate(x):
        # the README's ResNet-20 wall: encryption of the input vectors + the forward, synced (decryption after);
        # then the same input again as client ciphertexts (encrypt timed alone, the server forward alone)
        vals = run.input_values(xi)
        t0 = time.time()
        regs = run.run(vals=vals)
        run.fhe.device_sync()
        walls.append(time.time() - t0)
        t1 = time.time()
        lgs.append(run.logits(regs))
        decs.append(time.time() - t1)
        if i == 0 and ntt_gb:       # stored NTT rows (exec.coeff_ntt_gb): 5 GB of the device free after the capture
            st, free = run.sess.stream_stats(), run.fhe.mem_info()[0]
            print(f"[resnet18] stored NTT rows {st.get('ntt_rows', 0)} ({st.get('ntt_bytes', 0) / 1e9:.2f} of "
                  f"{st.get('ntt_capacity', 0) / 1e9:.2f} GB); device free after the capture {free / 1e9:.2f} GB",
                  flush=True)
            if free < 5e9:
                raise RuntimeError(f"exec.coeff_ntt_gb={ntt_gb}: {free / 1e9:.2f} GB of the device free after the "
                                   f"capture, under 5 GB: lower PC_COEFF_NTT_GB")
        if a.split_n is not None and i >= a.split_n:     # past the split-timed images: the wall only
            print(f"[resnet18] image {i}: wall {walls[-1]:.3f}s label {y[i]} ours {lgs[-1].argmax()} ref "
                  f"{ref[i].argmax()} max|dlogit| {np.abs(lgs[-1] - ref[i]).max():.3g}", flush=True)
            continue
        t2 = time.time()
        vals = run.input_values(xi)
        x0 = run.encrypt_inputs(vals)
        run.fhe.device_sync()
        encs.append(time.time() - t2)
        t3 = time.time()
        regs = run.run(x0=x0)
        run.fhe.device_sync()
        srv.append(time.time() - t3)
        del x0, regs
        print(f"[resnet18] image {i}: wall {walls[-1]:.3f}s (server {srv[-1]:.3f}s, client encode+encrypt "
              f"{encs[-1]:.4f}s, decrypt+decode {decs[-1]:.4f}s) label {y[i]} ours {lgs[-1].argmax()} ref "
              f"{ref[i].argmax()} max|dlogit| {np.abs(lgs[-1] - ref[i]).max():.3g}", flush=True)
    print(f"[resnet18] s/image median {np.median(walls):.3f} (walls {' '.join(f'{w:.3f}' for w in walls)})", flush=True)
    e2e = np.asarray(walls) + np.asarray(decs)      # client encode + encrypt, the server, decrypt + decode
    print(f"[resnet18] e2e (encrypt + server + decrypt) s/image median {np.median(e2e):.3f} "
          f"(e2e {' '.join(f'{w:.3f}' for w in e2e)})", flush=True)
    print(f"[resnet18] server-only median {np.median(srv):.3f}s, client encode+encrypt median {np.median(encs):.4f}s, "
          f"decrypt+decode median {np.median(decs):.4f}s", flush=True)
    if run.bank is not None:
        st = run.sess.stream_stats()
        print(f"[resnet18] stream stats {dict(st)}", flush=True)
        if st.get("overflows", 0):
            raise RuntimeError(f"streamed coefficient rows clamped {st['overflows']} times: wrong results")
    run.close()
    return np.stack(lgs)


def _doc(a):
    """The configs.json (the plan's, else --configs, else the default)."""
    from perseus._paths import resolve
    if a.configs is None and a.plan:
        from perseus.config import plan_configs
        a.configs = plan_configs(a.plan)
    return json.load(open(resolve(a.configs or DEFAULT_CONFIGS)))


def guarded(lg, bound):
    """The client's guard (configs.json "lp" "guard"): the class of each row of decrypted logits, -1 where a logit is
    not finite or past `bound` (lowdepth.GUARD x the float network's largest |logit| on the calibration images): an
    input beyond the activations' range, whose logits are garbage. None: no guard (argmax)."""
    cls = lg.argmax(1)
    if bound is not None:
        cls[~(np.isfinite(lg).all(1) & (np.abs(np.nan_to_num(lg, nan=np.inf)).max(1) <= bound))] = -1
    return cls


def main(argv=None, results=None):
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--sim", action="store_true", help="float64 torch with the approximate ReLU / pool (no FHE)")
    mode.add_argument("--mirror", action="store_true", help="plaintext mirror (NumpyOps)")
    mode.add_argument("--fake", action="store_true", help="the CPU twin (perseus.impl.fakecap)")
    mode.add_argument("--plan", default=None, help="GPU, planned: the bootstrap_placements dir (default: the default plan)")
    ap.add_argument("--capture", default=None)
    ap.add_argument("--one-stage", action="store_true", default=True)
    ap.add_argument("--twin-limit", type=int, default=400)
    ap.add_argument("--twin-bts-out", type=int, default=32)
    ap.add_argument("--structure-only", action="store_true")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--pt-rows", type=int, default=0)
    ap.add_argument("--compile-only", action="store_true")
    ap.add_argument("--refs-only", action="store_true", help="compute (and cache: R18_REF_CACHE) the references, exit")
    ap.add_argument("--split-n", type=int, default=None, help="time the client / server split on the first N images only")
    ap.add_argument("--eager-ab", action="store_true", help="--graphs: time up to 4 images eager first, same session")
    ap.add_argument("--graphs", action=argparse.BooleanOptionalAction, default=True,
                    help="--plan: replay as CUDA graphs (the first image captures; default on, -1.8 %% vs eager)")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--configs", default=None)
    ap.add_argument("--exact-relu", action="store_true")
    ap.add_argument("--key-layout", choices=("dense", "packed"), default=None, help="default by card: defaults.apply_card")
    ap.add_argument("--low-band", type=int, default=6, help="band the model's rotation keys at this top limb (0: "
                    "full band; the convs run at limb 6: same speed, keys -4.6 GB)")
    ap.add_argument("--pool", type=int, default=64)
    ap.add_argument("--input-level", type=int, default=48, help="encrypt the input at this level (twin / plan; the plan's capture)")
    ap.add_argument("--real", action="store_true", help="real packing (no complex pairs)")
    ap.add_argument("--fold", action="store_true", help="convs with one real output ciphertext take its real part once (mconv.RealOutMap: half the products; a lone real input folded); the plan's capture sets it")
    ap.add_argument("--drop-dead", action="store_true", help="leave the stem channels whose ReLU output is 0 on every input (weights.dead_stem) out of the stem conv, the pool and the stem ReLU (exact); the plan's capture sets it")
    ap.add_argument("--pool-late", action="store_true", help="the stem ReLU multiplies by the pool's scale ratio after its refresh (exact; no refresh on the last comparison's other operand); the plan's capture sets it")
    ap.add_argument("--head-copies", action="store_true", help="the fc on the output's free copies (model._head_copies: 24 products for 576; exact); the plan's capture sets it")
    ap.add_argument("--conv-step", action="store_true", help="the convs in a step of their own (the plan's capture: "
                    "a plan forbidding refreshes there refreshes the split reals, as pairs)")
    ap.add_argument("--stream", default="all", help="convs whose plaintexts stream as coefficient rows: all, none "
                    "(every plaintext resident), or name prefixes (layer4,layer3.1)")
    a = ap.parse_args(argv)
    if not (a.sim or a.mirror or a.fake or a.plan):
        from perseus.examples.defaults import default_plan, on_one_gpu
        a.plan = default_plan("resnet18", one_gpu=on_one_gpu())
    if a.plan:      # the model switches the plan's capture ran with (PLAN_CMD.txt capture=)
        from perseus._paths import resolve as _res
        from perseus.config import _plan_cmd
        cap = (_plan_cmd(_res(a.plan)).get("capture") or "").split()
        a.conv_step = a.conv_step or "--conv-step" in cap
        a.fold = a.fold or "--fold" in cap
        a.drop_dead = a.drop_dead or "--drop-dead" in cap
        a.pool_late = a.pool_late or "--pool-late" in cap
        a.head_copies = a.head_copies or "--head-copies" in cap
        if "--input-level" in cap:
            a.input_level = int(cap[cap.index("--input-level") + 1])
        if os.path.realpath(_res(a.plan)) == os.path.realpath(_res(DEFAULT_PLAN)):      # its kernels (one GPU)
            from perseus.examples.defaults import apply_card, apply_env, on_one_gpu
            if on_one_gpu():
                apply_env("resnet18")
            a.device = None
            apply_card("resnet18", a)
    a.key_layout = a.key_layout or "packed"
    from perseus._paths import resolve
    from . import weights as R
    from .model import relu_exact
    sd = R.state_dict()
    x, y = R.images(R.test_indices(a.n, a.start))
    a.dead = R.dead_stem(R.blocks(sd)[0]) if a.drop_dead else ()
    a.scales = None
    ref_relu = ref_mx = None
    if a.exact_relu:
        act = relu_exact
    elif "lp" in _doc(a):        # lowdepth.py: per-channel scales, one series per ReLU, the corrected convs
        from .lowdepth import Act as LpAct
        from .model import lp_act
        a.lp = _doc(a)["lp"]
        a.scales = {k: np.asarray(v["B"], dtype=np.float64) for k, v in a.lp["sites"].items()}
        act = lp_act(a.lp)
        sim = LpAct(a.lp)
        ref_relu, ref_mx = sim, sim.mx
    else:
        from perseus.calibrate.approximations.relu import relu_apply
        from .model import relu_act
        import torch
        doc = _doc(a)
        act, stages, B = relu_act(doc["relu"])
        mp_st = act.mp_stages or stages
        a.scales = B
        bc = lambda v: v[:, None, None] if np.ndim(v) else v        # per-channel scales on (n, C, H, W)
        ref_relu = lambda t, site: torch.from_numpy(relu_apply(t.numpy(), bc(B[site]), stages))
        ref_mx = lambda p, q, site: q + torch.from_numpy(relu_apply((p - q).numpy(), 2 * bc(B["stem"]), mp_st))
        if switch("R18_SIM_EXACT", "") in ("mp", "relu"):     # --sim attribution: one part exact
            if switch("R18_SIM_EXACT") == "mp":
                ref_mx = None
            else:
                ref_relu = None

    def batched(fn):
        return np.concatenate([fn(x[i:i + 50]) for i in range(0, len(x), 50)])
    cache = switch("R18_REF_CACHE", "")       # the float references, computed once (e.g. off the GPU job)
    key = json.dumps([a.n, a.start, a.exact_relu, os.path.basename(os.path.dirname(resolve(a.configs or DEFAULT_CONFIGS)))
                      if not a.exact_relu else "", switch("R18_SIM_EXACT", "")] + (["dead"] if a.drop_dead else []))
    if cache and os.path.exists(cache) and str(np.load(cache)["key"]) == key:
        exact, ref = np.load(cache)["exact"], np.load(cache)["ref"]
        print(f"[resnet18] float references from {cache}", flush=True)
    else:
        exact = batched(lambda xb: R.reference(sd, xb))
        ref = batched(lambda xb: R.reference(sd, xb, ref_relu, ref_mx, dead=a.dead))  # what the encrypted run approximates
        if cache:
            np.savez(cache, key=key, exact=exact, ref=ref)
        if getattr(ref_relu, "over", None) is not None:     # lowdepth.Act: the largest |input / B| it was given
            print(f"[resnet18] approximate activations: max |u| {ref_relu.over:.3f} over the {len(x)} images", flush=True)
    if a.refs_only:
        print(f"[resnet18] references: float top1 {int((exact.argmax(1) == y).sum())}/{len(y)}, approx top1 "
              f"{int((ref.argmax(1) == y).sum())}/{len(y)}", flush=True)
        return 0
    if a.sim:
        lg = ref
    else:
        if a.plan:
            a.plan = resolve(a.plan)
        lg = (_mirror if a.mirror else _fake if a.fake else _planned)(a, sd, act, x, y, ref)
    if lg is None:
        return 0
    err = np.abs(lg - ref).max()
    bound = (_doc(a).get("lp") or {}).get("guard", {}).get("bound")
    cls = guarded(lg, bound)
    for i in np.flatnonzero(cls < 0):
        print(f"[resnet18] ERROR image {i}: decrypted logits out of range (max |logit| {np.abs(lg[i]).max():.3g} > "
              f"{bound:.3g}, or not finite): the image left the activations' input range; no class", flush=True)
    agree = int((cls == ref.argmax(1)).sum())
    agree_x = int((cls == exact.argmax(1)).sum())
    print(f"[resnet18] SUMMARY n={a.n} top1={int((cls == y).sum())}/{a.n} (float64 model "
          f"{int((exact.argmax(1) == y).sum())}/{a.n}) agree-with-ref={agree}/{a.n} agree-with-float={agree_x}/{a.n} "
          f"max|dlogit|={err:.3g}" + (f" rejected={int((cls < 0).sum())}" if bound is not None else ""), flush=True)
    if results is not None:
        results({"n": a.n, "top1": int((cls == y).sum()), "exact_top1": int((exact.argmax(1) == y).sum()),
                 "agree": agree, "max_dlogit": float(err), "rejected": int((cls < 0).sum())})
    return 0


if __name__ == "__main__":
    sys.exit(main())
