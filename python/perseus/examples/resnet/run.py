"""ResNet-20 / CIFAR-10 encrypted inference, gated against the float64 model (top-1 agreement, logit error).

    python -m perseus.examples.resnet.run --mirror --n 1000          # plaintext mirror, composite ReLU
    tools/gpu.sh <log> python -m perseus.examples.resnet.run --eager --debug-refresh --n 4

`--eager --debug-refresh` runs every op on the device as it is issued (no plan); the eager session has no bootstrap,
so a ciphertext at the level limit is refreshed by decrypt + re-encrypt: a check of the device ops, not an encrypted
run (that is the planned path).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

DEFAULT_CONFIGS = "configs/model/approximation/resnet20_cifar10/configs.json"
TFHE_SCALE = 0.5        # --tfhe: the ReLU inputs read x / (B TFHE_SCALE) (the sign LUT's (-2, 2))


def relu_act(section):
    """(act(ops, cts, site), stages, {site: B}) from the configs.json "relu" section; the act reads inputs already
    divided by their B (model.ResNet20 with scales=B). "eval": "folded" evaluates by impl/relu.relu_folded."""
    from perseus.impl.relu import relu_config, relu_folded, relu_unit, unit_stages
    stages, B = relu_config(section)
    coefs = unit_stages(stages)
    unit = relu_folded if section.get("eval") == "folded" else relu_unit

    def act(ops, xs, site, gain=1.0, geom=None):
        return [unit(ops, x, coefs, gain) for x in xs]
    return act, stages, B


def tfhe_act(ops, xs, site, gain=1.0, geom=None):
    """gain * ReLU by scheme switching (impl/tfhe.py): x * (gain * step(x)) with the sign from a TFHE LUT on the
    layout's valid slots of the first channel copy, written to every copy by the switch's repack (impl/conv.py fills a
    ciphertext with Q / cpc copies of its channels; the gaps come back zero), one product. The sign LUT reads x on
    (-2, 2): with --tfhe the scales are B TFHE_SCALE, x = input / (B / 2) on (-1.33, 1.33), twice the resolution a
    general LUT's [-1, 1) would allow (ReLU is positively homogeneous: the network is unchanged)."""
    from perseus.impl import tfhe
    from perseus.impl.conv import S
    masks = geom.pack(np.ones((geom.C, geom.H, geom.H)))
    lut = tfhe.scaled_step(gain)
    span = geom.cpc * S            # one copy of the channels
    copies = list(range(span, geom.slots, span))
    out = []
    for j, x in enumerate(xs):
        idx = np.nonzero(np.real(masks[j][:span]))[0]
        sl = tfhe.register_slots(f"g{geom.C}x{geom.H}/{geom.g}.{j}", idx, copies)
        s = tfhe.tfhe_lut(ops, x, lut, sl)
        out.append(np.real(x) * s if isinstance(x, np.ndarray) else ops.mult(x, s))
    return out


def _onehot_check(a, lg, oh):
    """--tfhe-argmax: the encrypted one-hot against the argmax of the decrypted logits (also `a.onehot_agree`)."""
    if not a.tfhe_argmax:
        return
    oh = np.asarray(oh)
    valid = (np.abs(oh - np.rint(oh)) < 0.1).all(1) & (np.rint(oh).sum(1) == 1)
    agree = int((valid & (oh.argmax(1) == lg.argmax(1))).sum())
    a.onehot_agree = agree
    top2 = np.sort(lg, 1)[:, -2:]
    print(f"[resnet] ARGMAX one-hot == argmax(decrypted logits): {agree}/{len(lg)} (valid one-hots {int(valid.sum())}; "
          f"smallest top-2 gap {float((top2[:, 1] - top2[:, 0]).min()):.3g}; max |one-hot error| "
          f"{float(np.abs(oh - np.rint(oh)).max()):.3g})", flush=True)


def _mirror(a, sd, act, x, y, ref):
    from perseus.impl.ops import NumpyOps
    from .model import ResNet20
    m = ResNet20(sd, act, scales=a.scales, argmax=a.tfhe_argmax, conv_m=a.conv_m)
    ops = NumpyOps()
    outs = [m.forward(ops, m.encode(xi)) for xi in x]
    lg = np.stack([m.logits(o) for o in outs])
    if a.tfhe_argmax:
        _onehot_check(a, lg, [m.onehot(o) for o in outs])
    return lg


def _eager(a, sd, act, x, y, ref):
    from perseus import _pc
    from perseus.impl.ops import FheOps
    from .model import ResNet20
    m = ResNet20(sd, act, scales=a.scales, conv_m=a.conv_m)
    cfg = _pc.Config.preset(a.preset)
    t0 = time.time()
    keys = _pc.KeySource.generate(m.rotations(), layout=a.key_layout, seed=0)
    sess = _pc.Session(cfg, keys, pool=a.pool, pt_slots=a.pt_slots, debug_refresh=a.debug_refresh).complete_setup()
    ops = FheOps.from_session(sess)
    fhe = sess.fhe
    print(f"[resnet] session {fhe.slots} slots, {len(m.rotations())} rotation keys, setup {time.time() - t0:.1f}s, "
          f"level limit {fhe.level_limit()}", flush=True)
    lgs, walls = [], []
    for i, xi in enumerate(x):
        cts = [fhe.encrypt(v, 0) for v in m.encode(xi)]
        t0 = time.time()
        out = m.forward(ops, cts)
        vals = [np.real(fhe.decrypt_slots_complex(c)) for c in out]
        walls.append(time.time() - t0)
        lg = m.logits(vals)
        lgs.append(lg)
        print(f"[resnet] image {i}: wall {walls[-1]:.2f}s label {y[i]} ours {lg.argmax()} ref {ref[i].argmax()} "
              f"max|dlogit| {np.abs(lg - ref[i]).max():.3g}", flush=True)
    sess.close()
    print(f"[resnet] s/image median {np.median(walls):.2f}", flush=True)
    return np.stack(lgs)


def _twin(a, net, impl=None):
    """The CPU twin session (perseus.impl.fakecap) and the model on it; `--capture` writes the stage graphs. `impl`:
    the driver class (default ResnetImpl)."""
    from perseus.runner import env
    from perseus.impl import fakecap
    from perseus.impl.layout import Dims
    from .impl import ResnetImpl
    impl = impl or ResnetImpl
    over = dict(kv.split("=", 1) for kv in a.set)
    if a.plan:      # the record runs under the plan's runtime switches, as its capture did (--set wins)
        from perseus.config import _plan_cmd, _runtime_line
        line = _plan_cmd(a.plan).get("runtime")
        over = {**(_runtime_line(line) if line else {}), **over}
    over.setdefault("AUTO_BTS_LEVEL", str(a.twin_limit))     # the twin's ceiling, stamped in the capture's Config too
    env.export_env(None, chain="n32", CKKS_COMPLEX="1", **over)
    fakecap.session_env(env.ENV, {"CKKS_COMPLEX": "1", **over})
    # the reactive ceiling at the planner's (make_plan.sh MAX_LEVEL): a stage output the twin refreshed reactively
    # would carry that refresh's name, which the compiled program (reactive refreshes erased) does not produce
    _, inf = fakecap.make_session(Dims.gpt2(), set(net.rotations()), limit=a.twin_limit, bts_out=a.twin_bts_out)
    model = impl(inf, net, core=fakecap.core)
    if a.capture:
        model.set_capture(a.capture)
        from perseus.impl.magtape import save_rot_steps
        save_rot_steps(a.capture, inf.fhe.loaded_rot_steps)
        inf.fhe.magnitude_suppressed = a.structure_only     # the planner reads the twin's magnitudes
    return model


def _fake(a, sd, act, x, y, ref):
    from .model import ResNet20
    net = ResNet20(sd, act, scales=a.scales, refresh=not a.one_stage, one_stage=a.one_stage, argmax=a.tfhe_argmax,
                   conv_m=a.conv_m)
    model = _twin(a, net)
    lgs, ohs = [], []
    for i, xi in enumerate(x[:1] if a.capture else x):
        t0 = time.time()
        xs, _, _ = model.prefill(xi)
        lgs.append(model.logits(xs))
        if a.tfhe_argmax:
            ohs.append(model.net.onehot([np.real(model.rt.ops.decrypt_slots_complex(c)) for c in xs]))
        print(f"[resnet] twin image {i}: {time.time() - t0:.1f}s ours {lgs[-1].argmax()} ref {ref[i].argmax()} "
              f"max|dlogit| {np.abs(lgs[-1] - ref[i]).max():.3g}", flush=True)
    if a.capture:
        print(f"[resnet] captured {model.n_layers} stages -> {a.capture}", flush=True)
    if ohs:
        _onehot_check(a, np.stack(lgs), ohs)
    return np.stack(lgs + [ref[i] for i in range(len(lgs), len(x))])


def _planned(a, sd, act, x, y, ref):
    from perseus import _pc
    from perseus.runner.planned import plan_config
    from .impl import ResnetPlanned
    from .model import ResNet20
    net = ResNet20(sd, act, scales=a.scales, refresh=not a.one_stage, one_stage=a.one_stage, argmax=a.tfhe_argmax,
                   conv_m=a.conv_m)
    model = _twin(a, net)
    cfg = plan_config(a.plan, graphs=a.graphs)
    keys = _pc.KeySource.generate([], conj=True, layout=a.key_layout)
    work = a.work_dir or os.path.join(os.environ.get("PC_WORK_DIR", "/tmp"), f"resnet_{os.getpid()}")
    run = ResnetPlanned(model, a.plan, cfg, keys, work_dir=work, pt_rows=a.pt_rows, pool=a.pool,
                        log=lambda m: print(m, flush=True))
    run.tfhe_chunk = a.tfhe_chunk if (a.tfhe or a.tfhe_argmax) else 0
    t0 = time.time()
    run.prepare(x[0])
    progs = [run.progs[lab] for lab in run.labels]
    print(f"[resnet] compiled {len(progs)} stages: record {run.record_s:.1f}s compile {run.compile_s:.1f}s; "
          f"{sum(p.n_bootstraps for p in progs)} bootstraps, registers {run.n_regs}", flush=True)
    if a.compile_only:
        return None
    run.setup(x[0])
    print(f"[resnet] planned setup {time.time() - t0:.1f}s; device free {run.fhe.mem_info()[0] / 2 ** 30:.2f} GB",
          flush=True)
    lgs, walls, ohs = [], [], []
    for i, xi in enumerate(x):
        vals = run.input_values(xi)
        t0 = time.time()
        regs = run.run(vals=vals)
        run.fhe.device_sync()
        walls.append(time.time() - t0)
        lgs.append(run.logits(regs))
        if a.tfhe_argmax:
            ohs.append(run.onehot(regs))
        print(f"[resnet] image {i}: wall {walls[-1]:.3f}s label {y[i]} ours {lgs[-1].argmax()} ref {ref[i].argmax()} "
              f"max|dlogit| {np.abs(lgs[-1] - ref[i]).max():.3g}", flush=True)
    print(f"[resnet] s/image median {np.median(walls):.3f} (walls {' '.join(f'{w:.3f}' for w in walls)})", flush=True)
    if ohs:
        _onehot_check(a, np.stack(lgs), ohs)
    run.close()
    return np.stack(lgs)


def main(argv=None, results=None):
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--mirror", action="store_true", help="plaintext mirror (NumpyOps)")
    mode.add_argument("--eager", action="store_true", help="GPU, eager (needs --debug-refresh)")
    mode.add_argument("--fake", action="store_true", help="the CPU twin (perseus.impl.fakecap)")
    mode.add_argument("--plan", default=None, help="GPU, planned: the bootstrap_placements dir (default: the default plan)")
    ap.add_argument("--capture", default=None, help="--fake: write the stage graphs here")
    ap.add_argument("--one-stage", action="store_true", help="twin / plan: the network as one stage")
    ap.add_argument("--twin-limit", type=int, default=50, help="the twin's reactive refresh ceiling")
    ap.add_argument("--twin-bts-out", type=int, default=32, help="the twin's refresh landing (the route the run takes)")
    ap.add_argument("--structure-only", action="store_true", help="--capture without magnitudes")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--pt-rows", type=int, default=28)
    ap.add_argument("--compile-only", action="store_true")
    ap.add_argument("--graphs", action="store_true", help="--plan: replay as CUDA graphs (the first image captures)")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--configs", default=None)
    ap.add_argument("--exact-relu", action="store_true", help="the exact max (mirror only)")
    ap.add_argument("--tfhe", action="store_true", help="the ReLU's sign by CKKS -> TFHE -> CKKS (planned / twin / mirror)")
    ap.add_argument("--tfhe-chunk", type=int, default=4096, help="--tfhe --plan: values per switch pass")
    ap.add_argument("--tfhe-argmax", action="store_true", help="a last stage: the encrypted one-hot of the argmax (TFHE)")
    ap.add_argument("--preset", default="n32_gpt2_decode")
    ap.add_argument("--debug-refresh", action="store_true",
                    help="eager: refresh by decrypt + re-encrypt (the eager session has no bootstrap; NOT encrypted end to end)")
    ap.add_argument("--key-layout", choices=("dense", "packed"), default="packed")
    ap.add_argument("--pool", type=int, default=None, help="ciphertext slots on the device (default: 256 eager, 32 planned)")
    ap.add_argument("--pt-slots", type=int, default=8)
    a = ap.parse_args(argv)
    if not (a.mirror or a.eager or a.fake or a.plan):
        from perseus.examples.defaults import default_plan
        a.plan, a.one_stage = default_plan("resnet"), True
    if a.pool is None:
        a.pool = 256 if a.eager else 32
    from perseus._paths import resolve
    from . import weights as R
    from .model import relu_exact
    sd = R.state_dict()
    x, y = R.cifar10(a.n, a.start)
    a.scales, a.conv_m = None, None
    if a.exact_relu:
        act, ref_relu = relu_exact, None
    else:
        from perseus.calibrate.approximations.relu import relu_apply
        import torch
        if a.configs is None and a.plan:
            from perseus.config import plan_configs
            a.configs = plan_configs(a.plan)
        doc = json.load(open(resolve(a.configs or DEFAULT_CONFIGS)))
        section = doc["relu"]
        a.conv_m = doc.get("conv", {}).get("baby_steps")
        act, stages, B = relu_act(section)
        a.scales = B
        ref_relu = lambda t, site: torch.from_numpy(relu_apply(t.numpy(), B[site], stages))
        if a.tfhe:      # the exact sign (up to the switch's noise band): the reference is the exact model
            act, ref_relu = tfhe_act, None
            a.scales = {k: v * TFHE_SCALE for k, v in B.items()}
    exact = R.reference(sd, x)
    ref = R.reference(sd, x, ref_relu)          # what the encrypted run approximates
    if a.plan:
        a.plan = resolve(a.plan)
    lg = (_mirror if a.mirror else _eager if a.eager else _fake if a.fake else _planned)(a, sd, act, x, y, ref)
    if lg is None:
        return 0
    err = np.abs(lg - ref).max()
    agree = int((lg.argmax(1) == ref.argmax(1)).sum())
    print(f"[resnet] SUMMARY n={a.n} top1={int((lg.argmax(1) == y).sum())}/{a.n} (exact model "
          f"{int((exact.argmax(1) == y).sum())}/{a.n}) agree-with-ref={agree}/{a.n} max|dlogit|={err:.3g}", flush=True)
    if results is not None:
        results({"n": a.n, "top1": int((lg.argmax(1) == y).sum()), "exact_top1": int((exact.argmax(1) == y).sum()),
                 "agree": agree, "max_dlogit": float(err), "onehot_agree": getattr(a, "onehot_agree", None)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
