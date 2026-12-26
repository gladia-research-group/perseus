"""BERT-base SST-2 encrypted on perseus.impl: client embeddings -> 12 encrypted post-LN blocks (bidirectional
attention, blocked layout, PCMM linears) -> client pooler + classifier, gated against the float64 model.

    .venv/bin/python -m perseus.examples.bert.run_bert --fake [--text 128 | --sst2 0,1,2] [--layers 12]
        [--capture graphs/X --structure-only] [--plan bootstrap_placements/X] [--check]
    tools/gpu.sh <log> .venv/bin/python -m perseus.examples.bert.run_bert --text 128 \
        [--plan bootstrap_placements/bert_sst2_128] [--check]   # default plan: perseus.defaults

The device path runs planned only (transformer.planned.EncoderPlanned): the forward's op stream recorded once
on the CPU twin, every block a compiled Program run in Rust, the PCMM linears and the CCMM attention `Finish` ops
served by the session's matmul services.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

from perseus.runner import whole_input as R
from perseus.settings import switch, switch_on

CONFIGS = "configs/model/approximation/bert_base_n32_t128/configs.json"
# the arm's switches (a plan's runtime line carries them; the shell wins)
ARM = {"PF_LAYOUT": "blocked", "PF_LINEAR": "pcmm", "LN_CHEB": "1", "SM_CHEB_GS": "1", "GELU_FOLD": "1",
       "IMPL_SCOPED_NAMES": "1"}


def inputs(a, T):
    """[(name, ids, n real tokens, label)]."""
    from . import data as D
    out = []
    if a.text == "128":
        ids, n = D.text128()
        out.append(("text128", ids, n, 1))
    if a.sst2:
        idx = (list(range(*[int(v) for v in a.sst2.split(":")])) if ":" in a.sst2
               else [int(i) for i in a.sst2.split(",")])
        sents = D.sentences(max(idx) + 1)
        for i in idx:
            s, lab = sents[int(i)]
            ids, n = D.encode(s, T)
            out.append((f"sst2[{i}]", ids, n, lab))
    if a.draw:
        out += [(f"drawn[{i}]", ids, n, None) for i, (ids, n) in enumerate(D.drawn(a.draw, a.draw_seed, T))]
    return out


def verdict(h, ref, label, cl):
    """The client's logits from the decrypted hidden rows against the float64 model's: (agree, KL, the line)."""
    from . import data as D
    got, want = D.head(h[0], cl), D.head(ref[-1][0], cl)
    kl = D.kl2(got, want)
    agree = int(np.argmax(got) == np.argmax(want))
    return agree, kl, (f" logits={np.round(got, 4).tolist()} ref={np.round(want, 4).tolist()} agree={agree} "
                       f"label={label} KL={kl:.3g} cls_maxerr={np.abs(h[0] - ref[-1][0]).max():.3g}")


def _planned(a, model, groups, cl, st, results=None):
    """PLANNED on the new runtime, one recorded stream per real-token count n: record + compile + session, an untimed
    warm-up forward of another input of the same length (BERT_WARMUP, default 1: the first input with the tokens
    between [CLS] and [SEP] reversed), then `--repeat` timed forwards per input (each: block 0's inputs encrypted,
    every block issued, the device drained)."""
    from perseus.transformer.planned import EncoderPlanned
    from perseus.transformer.report import max_error

    from . import data as D
    whole = model.n_layers == 12
    rows_out = []
    for n, items in groups.items():
        model.rt.forget_masks()         # the previous token count's masks
        args, kw = R.planned_args(a, "m10_bert")
        if not a.work_dir:
            kw["work_dir"] += f"_{n}"
        run = EncoderPlanned(model, *args, n_keys=n, **kw, **R.ccmm_points(a))
        _name, ids0, _n, _lab = items[0]
        rows0 = D.embed(ids0, cl)
        t_set = time.time()
        run.prepare(rows0)
        bts = R.sites(run)
        print(f"[bert] compiled {len(run.labels)} blocks (n={n}): record {run.record_s:.1f}s compile "
              f"{run.compile_s:.1f}s; {bts.refreshes} refresh sites + {bts.outputs} PCMM/CCMM outputs ({bts.finishes} "
              f"finishes) = {bts.total} bts, registers {run.n_regs}", flush=True)
        if a.compile_only:
            continue
        run.setup(rows0)
        free0 = R.free_gb(run)
        keys_asked = run.key_manifest() if results is not None else None
        print(f"[bert] planned setup {time.time() - t_set:.1f}s; device free {free0:.2f} GB", flush=True)
        if switch_on("BERT_WARMUP", "1"):
            wids = np.array(ids0)
            wids[1:n - 1] = wids[1:n - 1][::-1].copy()
            t_w = time.time()
            run.run(vals=run.input_values(D.embed(wids, cl)))
            run.fhe.device_sync()
            print(f"[bert] warm-up forward (other input) {time.time() - t_w:.2f}s", flush=True)
        for name, ids, _n, label in items:
            rows = D.embed(ids, cl)
            vals = run.input_values(rows)
            ref = D.exact_blocks(st, rows, n, model.n_layers)
            walls, frees = [], []
            for k in range(max(1, a.repeat)):
                f = R.forward(run, vals)
                walls.append(f.wall)
                frees.append(f.free)
                kl_k = f", KL {verdict(run.hidden(), ref, label, cl)[1]:.3g}" if whole else ""   # each forward's own noise
                print(f"[bert] {name} forward {k}: wall {f.wall:.2f}s host issue {f.host:.2f}s"
                      + (f" metadata mismatches {f.mismatches}" if a.check_meta else "") + f", free {f.free} GB{kl_k}",
                      flush=True)
            wall = sorted(walls)[len(walls) // 2]
            if switch("PF_GRAPH_VERIFY") and a.graphs:
                run.verify_graphs(vals)     # graph replay vs eager on one encryption, every block's output compared
            if a.check:
                for b in range(model.n_layers):
                    print(f"[bert] {name} block {b} {max_error(run.hidden(b), ref[b][:n], 'pos')}", flush=True)
            line = f"[bert] SUMMARY {name} T={a.tokens} n={n} wall={wall:.2f}s per_token={wall / a.tokens:.3f}s " \
                   f"bts={bts.total} walls={[round(w, 2) for w in walls]} free={frees}GB (setup {free0:.2f})"
            if whole:
                agree, kl, judged = verdict(run.hidden(), ref, label, cl)
                line += judged
                rows_out.append((agree, kl))
                if results is not None:
                    free, total = run.fhe.mem_info()
                    results({"name": name, "agree": agree, "kl": kl, "wall": wall, "walls": walls, "free_gb": frees,
                             "bts": bts.total, "plan": a.plan, "keys": keys_asked, "gpu_gb": (total - free) / 2 ** 30})
            print(line, flush=True)
        print(R.matmul_line(run), flush=True)
        run.close()
    return rows_out


def _fake(a, model, ins, cl, st):
    """The forward on the numpy fake (captures, CPU smokes)."""
    from perseus.transformer.report import max_error

    from . import data as D
    fhe, whole = model.inf.fhe, model.n_layers == 12
    rows_out = []
    for name, ids, n, label in ins:
        rows = D.embed(ids, cl)
        ref = D.exact_blocks(st, rows, n, model.n_layers) if (a.check or whole) else None
        seen = [int(fhe.total_bootstraps)]

        def on_block(b, Xs, s, name=name, ref=ref, n=n, seen=seen):
            seen.append(int(fhe.total_bootstraps))
            line = f"[bert] {name} block {b} {s:.2f}s bts={seen[-1] - seen[-2]}"
            if a.check:
                line += " " + max_error(model.hidden(Xs, model.last_ch), ref[b][:n], "pos")
            print(line, flush=True)
        t0 = time.time()
        Xs, ch, _rec = model.prefill(rows, n, on_block=on_block)
        wall = time.time() - t0
        line = f"[bert] SUMMARY {name} T={a.tokens} n={n} wall={wall:.1f}s per_token={wall / a.tokens:.3f}s " \
               f"bts={int(fhe.total_bootstraps) - seen[0]}"
        if whole:
            agree, kl, judged = verdict(model.hidden(Xs, ch), ref, label, cl)
            line += judged
            rows_out.append((agree, kl))
        print(line, flush=True)
    pc = getattr(model.rt, "pcmm", None)
    if pc is not None:
        print(f"[pcmm] calls={pc.calls} cap={pc.cap} land={pc.land}", flush=True)
    if a.profile and hasattr(model.rt.ops, "report"):
        print("[bert] per step:\n" + model.rt.ops.report_steps(1))
    return rows_out


def options():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=128, help="T: rows padded to it")
    ap.add_argument("--text", default="128", help="'128': the 128-token text; '' for none")
    ap.add_argument("--sst2", default="", help="SST-2 validation indices: comma-separated, or a range a:b")
    ap.add_argument("--draw", type=int, default=0, help="this many T-token texts of random SST-2 sentences")
    ap.add_argument("--draw-seed", type=int, default=0)
    R.session_options(ap, check="per-block maxerr against the float64 model")
    R.planned_options(ap)
    ap.add_argument("--repeat", type=int, default=1, help="planned: timed forwards per input (wall = median)")
    R.ccmm_options(ap)
    return ap


def main(argv=None, results=None):
    a = options().parse_args(argv)
    R.apply_defaults("bert", a, a.tokens)
    if R.no_plan(a, a.capture):
        return 2
    os.environ.setdefault("KV_ARENA_GB", "0")
    if R.busy(a):
        return 2
    from perseus._paths import resolve
    if a.plan:
        a.plan = resolve(a.plan)
    over = R.arm(a, CONFIGS, base=ARM)
    from perseus.impl import config, fakecap
    from perseus.impl.layout import Dims

    from . import data as D
    from .model import BertEncoder
    d, extra = Dims.gpt2(), set()
    if switch("PF_ATTN", "") == "ccmm":
        from perseus.impl.sinc_mha import rot_steps as mha_rot_steps
        extra = mha_rot_steps() | {16, d.N - 16}
    inf, sess = R.twin(d, over, extra=extra)
    st, cl = D.store(), D.client()
    model = BertEncoder(inf, st, config.load_configs(a.configs), core=fakecap.core, n_layers=a.layers,
                        profile=a.profile)
    R.start_capture(a, model)
    if a.plan and a.fake:
        model.load_plans(a.plan, range(model.n_layers))
    t_pre = time.time()
    model.preload_prefill()
    R.prepare_engines(model)
    print(f"[bert] configs={a.configs} weights {time.time() - t_pre:.1f}s plan={a.plan}", flush=True)
    ins = inputs(a, a.tokens)
    if a.fake:
        rows_out = _fake(a, model, ins, cl, st)
    else:
        groups = {}
        for item in ins:
            groups.setdefault(int(item[2]), []).append(item)
        rows_out = _planned(a, model, groups, cl, st, results)
    if rows_out:
        print(f"[bert] AGREE {sum(r[0] for r in rows_out)}/{len(rows_out)} medianKL "
              f"{float(np.median([r[1] for r in rows_out])):.3g} maxKL {max(r[1] for r in rows_out):.3g}", flush=True)
    model.close()
    sess.close()
    return 0


from perseus.compat import moved  # noqa: E402  (earlier names)

__getattr__ = moved(__name__)


if __name__ == "__main__":
    sys.exit(main())
