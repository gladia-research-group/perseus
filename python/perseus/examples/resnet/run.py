"""ResNet-20 / CIFAR-10 encrypted inference (perseus.convnet), gated against the float64 model (top-1 agreement, logit error).

    python -m perseus.examples.resnet.run --graphs --n 64            # planned, one image a run, the default plan
    python -m perseus.examples.resnet.run --graphs --batch 16 --n 64 # planned, 16 images in one run
    python -m perseus.examples.resnet.run --graphs --sign-relu       # planned, the composite-sign ReLU
    python -m perseus.examples.resnet.run --mirror --n 1000          # plaintext mirror (also with --batch 16, --sign-relu)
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

# perseus.convnet and the driver under it are imported in the functions: they read switches that main sets first

CONFIGS = "configs/model/approximation/resnet20/configs.json"
SIGN_CONFIGS = "configs/model/approximation/resnet20_cifar10/configs.json"
BATCH_CONFIGS = "configs/model/approximation/resnet20_batch16/configs.json"


def _net(a, act, argmax=True, **kw):
    """The network on the layout its configs name; `--tfhe-argmax`: with the argmax stage, `a.argmax`, unless `argmax` is
    False."""
    from perseus.convnet import layouts, network
    assert not (a.tfhe_argmax and "layout" in a.conv), "--tfhe-argmax: the gapped layout"
    net = network.Network(a.weights, act, layouts.layout(a.weights.arch, a.conv), **kw)
    if a.tfhe_argmax and argmax:
        from perseus.convnet.tfhe import Argmax
        a.argmax = Argmax(net.layout.fc.go)
        net.tail.append(("argmax", a.argmax))
    return net


def _inputs(net, x):
    """[(first image, what net.encode takes)]: one image each, or whole batches of net.batch images."""
    n = net.batch
    if n == 1:
        return list(enumerate(x))
    assert len(x) % n == 0, f"--n must be a multiple of {n}"
    return [(i, x[i:i + n]) for i in range(0, len(x), n)]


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


def _mirror(a, act, x, y, ref):
    from perseus.impl.ops import NumpyOps
    m = _net(a, act)
    ops = NumpyOps()
    outs = [m.forward(ops, m.encode(xi)) for _i, xi in _inputs(m, x)]
    lg = np.concatenate([np.atleast_2d(m.logits(o)) for o in outs])
    if a.tfhe_argmax:
        _onehot_check(a, lg, [a.argmax.onehot(o) for o in outs])
    return lg


def _eager(a, act, x, y, ref):
    from perseus import _pc
    from perseus.impl.ops import FheOps
    m = _net(a, act, argmax=False)          # no TFHE in the eager session
    assert m.batch == 1, "--eager runs one image at a time"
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


def _fake(a, act, x, y, ref):
    from perseus.convnet.driver import twin
    net = _net(a, act, refresh=not a.one_stage, one_stage=a.one_stage)
    model = twin(a, net)
    lgs, ohs = [], []
    inputs = _inputs(net, x)
    for i, xi in inputs[:1] if a.capture else inputs:
        t0 = time.time()
        xs, _, _ = model.prefill(xi)
        lgs.append(model.logits(xs))
        if np.ndim(lgs[-1]) == 2:
            lb = lgs.pop()
            lgs.extend(lb)
            print(f"[resnet] twin images {i}-{i + len(lb) - 1}: {time.time() - t0:.1f}s agree "
                  f"{int((lb.argmax(1) == ref[i:i + len(lb)].argmax(1)).sum())}/{len(lb)} max|dlogit| "
                  f"{np.abs(lb - ref[i:i + len(lb)]).max():.3g}", flush=True)
            continue
        if a.tfhe_argmax:
            ohs.append(a.argmax.onehot(model.values(xs)))
        print(f"[resnet] twin image {i}: {time.time() - t0:.1f}s ours {lgs[-1].argmax()} ref {ref[i].argmax()} "
              f"max|dlogit| {np.abs(lgs[-1] - ref[i]).max():.3g}", flush=True)
    if a.capture:
        print(f"[resnet] captured {model.n_layers} stages -> {a.capture}", flush=True)
    if ohs:
        _onehot_check(a, np.stack(lgs), ohs)
    return np.stack(lgs + [ref[i] for i in range(len(lgs), len(x))])


def _planned(a, act, x, y, ref):
    from perseus import _pc
    from perseus.convnet.driver import ResnetPlanned, twin, work_dir
    from perseus.runner.planned import plan_config
    net = _net(a, act, refresh=not a.one_stage, one_stage=a.one_stage)
    model = twin(a, net)
    cfg = plan_config(a.plan, graphs=a.graphs)
    keys = _pc.KeySource.generate([], conj=True, layout=a.key_layout)
    run = ResnetPlanned(model, a.plan, cfg, keys, work_dir=work_dir(a, "resnet"), pt_rows=a.pt_rows, pool=a.pool,
                        log=lambda m: print(m, flush=True))
    run.tfhe_chunk = a.tfhe_chunk if (a.tfhe or a.tfhe_argmax) else 0
    t0 = time.time()
    inputs = _inputs(net, x)
    run.prepare(inputs[0][1])
    progs = [run.progs[lab] for lab in run.labels]
    print(f"[resnet] compiled {len(progs)} stages: record {run.record_s:.1f}s compile {run.compile_s:.1f}s; "
          f"{sum(p.n_bootstraps for p in progs)} bootstraps, registers {run.n_regs}", flush=True)
    if a.compile_only:
        return None
    run.setup(inputs[0][1])
    print(f"[resnet] planned setup {time.time() - t0:.1f}s; device free {run.fhe.mem_info()[0] / 2 ** 30:.2f} GB",
          flush=True)
    n = net.batch
    lgs, walls, fwd, ohs = [], [], [], []
    for i, xi in inputs:        # the wall: from the images' packing and encryption to their decrypted logits
        t0 = time.time()
        vals = run.input_values(xi)
        t1 = time.time()
        regs = run.run(vals=vals)
        run.fhe.device_sync()
        t2 = time.time()
        lb = np.atleast_2d(run.logits(regs))
        walls.append(time.time() - t0)
        fwd.append(t2 - t1)
        lgs.append(lb)
        if a.tfhe_argmax:
            ohs.append(a.argmax.onehot(run.values(regs)))
        r = ref[i:i + n]
        print(f"[resnet] image{f's {i}-{i + n - 1}' if n > 1 else f' {i}'}: wall {walls[-1]:.4f}s (without packing and decryption {fwd[-1]:.4f}s) label "
              f"{' '.join(map(str, y[i:i + n]))} ours {' '.join(map(str, lb.argmax(1)))} ref {' '.join(map(str, r.argmax(1)))} "
              f"max|dlogit| {np.abs(lb - r).max():.3g}", flush=True)
    med = np.median(walls)
    print((f"[resnet] s/batch median {med:.4f}; " if n > 1 else "[resnet] ") + f"s/image median {med / n:.4f} (packing, encryption, "
          f"network, decryption; walls {' '.join(f'{w:.4f}' for w in walls)}); without packing and decryption {np.median(fwd):.4f}", flush=True)
    if ohs:
        _onehot_check(a, np.concatenate(lgs), ohs)
    run.close()
    return np.concatenate(lgs)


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
    ap.add_argument("--batch", type=int, choices=(1, 16), default=1, help="16: the default plan of 16 images in one run")
    ap.add_argument("--sign-relu", action="store_true",
                    help="the default plan of the composite-sign ReLU (resnet20_folded): deeper, closer to the exact ReLU")
    ap.add_argument("--configs", default=None)
    ap.add_argument("--exact-relu", action="store_true", help="the exact max (mirror only)")
    ap.add_argument("--tfhe", action="store_true", help="the ReLU's sign by CKKS -> TFHE -> CKKS (planned / twin / mirror)")
    ap.add_argument("--tfhe-chunk", type=int, default=4096, help="--tfhe --plan: values per switch pass")
    ap.add_argument("--tfhe-argmax", action="store_true", help="a last stage: the encrypted one-hot of the argmax (TFHE)")
    ap.add_argument("--preset", default="n32_gpt2_decode")
    ap.add_argument("--debug-refresh", action="store_true",
                    help="eager: refresh by decrypt + re-encrypt (the eager session has no bootstrap; NOT encrypted end to end)")
    ap.add_argument("--key-layout", choices=("dense", "packed"), default=None, help="default by card: defaults.apply_card")
    ap.add_argument("--pool", type=int, default=None, help="ciphertext slots on the device (default: 256 eager, 32 planned)")
    ap.add_argument("--pt-slots", type=int, default=8)
    a = ap.parse_args(argv)
    from perseus._paths import resolve
    from perseus.defaults import apply_card, apply_env, default_plan, on_one_gpu
    assert a.batch == 1 or not a.sign_relu, "--sign-relu: one image a run"
    if not (a.mirror or a.eager or a.fake or a.plan):
        model = "resnet_sign" if a.sign_relu else "resnet" if a.batch == 1 else "resnet_batch"
        a.plan, a.one_stage = default_plan(model, one_gpu=on_one_gpu()), True
        if a.plan is None:
            ap.error("--batch 16 runs on one GPU: its plan has not been run on two (unset PC_REMOTE_DEVICE / REMOTE)")
    if a.plan:
        a.plan = resolve(a.plan)
        for model in ("resnet", "resnet_batch"):        # their switches and kernels, also when --plan names them
            if os.path.realpath(a.plan) == os.path.realpath(resolve(default_plan(model))):
                apply_env(model)
                a.device = None
                apply_card(model, a)
    a.key_layout = a.key_layout or "packed"
    if a.pool is None:
        a.pool = 256 if a.eager else 32
    from perseus.convnet import activation, check
    from perseus.convnet import weights as W

    from . import weights as R
    a.weights = R.network(R.state_dict())
    x, y = R.cifar10(a.n, a.start)
    a.conv, act = {}, activation.Exact()
    if not a.exact_relu:
        if a.configs is None:
            from perseus.config import plan_configs
            by_plan = a.plan or (resolve(default_plan("resnet_sign")) if a.sign_relu else None)
            one = CONFIGS if a.mirror and not (a.tfhe or a.tfhe_argmax) else SIGN_CONFIGS
            a.configs = plan_configs(by_plan, BATCH_CONFIGS if a.batch > 1 else one)
        doc = json.load(open(resolve(a.configs)))
        a.conv, act = doc.get("conv", {}), activation.from_configs(doc)
        assert a.batch == 1 or a.conv.get("layout") == "batch16", "--batch 16 needs a plan / configs of the batch layout"
        a.one_stage = a.one_stage or "layout" in a.conv
        if a.tfhe:      # the exact sign (up to the switch's noise band): the reference is the exact model
            assert not isinstance(act, activation.Series), "--tfhe: a composite-sign configuration"
            from perseus.convnet.tfhe import SignSwitch
            act = SignSwitch(act.scales)
    exact = W.reference(a.weights, x)
    ref = W.reference(a.weights, x, act.float)          # what the encrypted run approximates
    lg = (_mirror if a.mirror else _eager if a.eager else _fake if a.fake else _planned)(a, act, x, y, ref)
    if lg is None:
        return 0
    r = check.compare(lg, ref, exact, y)
    print(f"[resnet] SUMMARY n={a.n} top1={r.top1}/{a.n} (exact model {r.float_top1}/{a.n}) agree-with-ref={r.agree}/{a.n} "
          f"max|dlogit|={r.max_error:.3g} agree-with-exact={r.agree_float}/{a.n}", flush=True)
    if results is not None:
        results({"n": a.n, "top1": r.top1, "exact_top1": r.float_top1, "agree": r.agree, "max_dlogit": r.max_error,
                 "onehot_agree": getattr(a, "onehot_agree", None)})
    return 0


from perseus.compat import moved  # noqa: E402  (earlier names)

__getattr__ = moved(__name__)


if __name__ == "__main__":
    sys.exit(main())
