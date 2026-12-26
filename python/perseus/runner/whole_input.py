"""What the runners of a whole-input model (GPT-2's prefill, BERT, ViT, Whisper's encoder) do alike: the command line,
the plan's switches in the environment, the CPU twin the op stream is recorded on, one timed forward of the compiled
run. Nothing here imports a model: its modules read their PF_* switches when they are imported, after `arm`."""
from __future__ import annotations

import dataclasses
import os
import sys
import time

from perseus._paths import resolve
from perseus.settings import switch

# sync-free encodes / PCMM / CCMM and StC-first power-of-two cache keys: the fastest measured config, at the same
# accuracy; the shell or --set overrides each
FAST = {"FIDESLIB_ENCODE_NOSYNC": "1", "FIDESLIB_CCMM_ASYNC": "1", "FIDESLIB_PCMM_NOSYNC": "1",
        "FIDESLIB_ENCODE_PINNED_RING": "256", "FIDESLIB_STC_POW2_KEY": "1"}


# ── the command line ──
def session_options(ap, check, fake="the numpy fake (perseus.impl.fakecap): no GPU", cpu=True):
    """The options every runner has; `check`: the help of --check."""
    ap.add_argument("--layers", type=int, default=None)
    ap.add_argument("--device", type=int, default=None, help="GPU index (default: the first of CUDA_VISIBLE_DEVICES)")
    ap.add_argument("--configs", default=None)
    ap.add_argument("--capture", default=None)
    ap.add_argument("--structure-only", action="store_true")
    ap.add_argument("--plan", default=None)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--force", action="store_true", help="run on a GPU other processes use")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--check", action="store_true", help=check)
    ap.add_argument("--fake", action="store_true", help=fake)
    if cpu:
        ap.add_argument("--cpu", action="store_true", help="the encrypted run on the host device (PERSEUS_DEVICE=cpu): "
                                                           "the GPU kernels' results, on the CPU")


def planned_options(ap, graphs="planned: replay each block as CUDA graphs", check_meta=True):
    ap.add_argument("--key-layout", choices=("dense", "packed"), default=None,
                    help="planned: rotation keys resident (dense) or 28-bit b + seed regenerated per use (packed); "
                         "default by card")
    ap.add_argument("--pt-rows", type=int, default=28, help="planned: rows per plaintext slot (0 = every prime)")
    ap.add_argument("--stc-cache", type=int, default=16, help="planned: StC-first last-stage cache entries")
    ap.add_argument("--graphs", action="store_true", help=graphs)
    if check_meta:
        ap.add_argument("--check-meta", action="store_true",
                        help="planned: compare every step's metadata with the compile")
    ap.add_argument("--work-dir", default=None, help="planned: where the recorded stream is written")
    ap.add_argument("--compile-only", action="store_true", help="planned: record + compile on the CPU, then stop")


def ccmm_options(ap):
    ap.add_argument("--ccmm-kappa", default="256,16",
                    help="planned: CCMM operating points QK,PV (SinCBoot input x kappa)")
    ap.add_argument("--ccmm-sweep", default="",
                    help="planned: comma list of kappas: QK / PV probe precision per kappa")


def ccmm_points(a):
    """The two options as the planned run takes them."""
    return {"ccmm_kappa": [float(x) for x in a.ccmm_kappa.split(",")],
            "ccmm_sweep": [float(x) for x in a.ccmm_sweep.split(",") if x]}


def apply_defaults(model, a, tokens=None):
    """perseus.defaults for `model`: its switches, the card's, its shipped plan."""
    from perseus.defaults import apply_card, apply_env, default_plan
    if a.cpu:
        os.environ["PERSEUS_DEVICE"] = "cpu"
    apply_env(model)
    apply_card(model, a)
    if a.plan is None and not (a.fake or a.capture):
        a.plan = default_plan(model, tokens)


def no_plan(a, capture=False):
    """Whether the command line asks for a device run without a plan (or, `capture`, for a capture on the device), said
    on stderr: the runtime has no eager device path, a forward is a planned run recorded on the CPU twin."""
    if a.fake or (a.plan and not capture):
        return False
    print("the device path runs planned (--plan); capture with --fake", file=sys.stderr)
    return True


def busy(a):
    """Whether other processes hold the GPU this run would take (said on stderr)."""
    if a.fake or a.compile_only or a.force:
        return False
    from perseus.runner.env import gpu_busy
    others = gpu_busy(a.device)
    if others:
        print(f"GPU {a.device} has other processes: {others}; refusing (use --force)", file=sys.stderr)
    return bool(others)


# ── the environment ──
def plan_file(plan, name):
    """The path of a plan's file, None when it has none."""
    path = os.path.join(resolve(plan), name) if plan else ""
    return path if path and os.path.exists(path) else None


def plan_configs(plan, default):
    """The approximation configs `plan` was cut for (the `configs=` line of its PLAN_CMD.txt), else `default`."""
    cmd = plan_file(plan, "PLAN_CMD.txt")
    if cmd:
        with open(cmd) as f:
            for line in f.read().splitlines():
                if line.startswith("configs="):
                    return line[len("configs="):].split()[0]
    return default


def pcmm():
    return switch("PF_LINEAR", "") == "pcmm"


def arm(a, configs, base=None, runtime=None, keep_visible=True):
    """Export the run's switches, weakest first: FAST under the shell, the model's `base`, the plan's `runtime` line
    (default: a.plan's), --set; a PF_* the shell sets wins over all. `keep_visible`: CUDA_VISIBLE_DEVICES stays the
    caller's, a.device is not written into it. Fills a.configs; returns the switches."""
    from perseus.runner import env
    over = {**{k: switch(k, v) for k, v in FAST.items()}, **(base or {}),
            **(env.plan_runtime(a.plan, "n32") if runtime is None else runtime),
            "GPT2_PACKING": "cachemir", **dict(kv.split("=", 1) for kv in a.set)}
    for k, v in over.items():
        if k.startswith("PF_"):
            os.environ.setdefault(k, str(v))
    if pcmm():
        calib = plan_file(a.plan, "pcmm_calib.json")            # a PCMM plan carries its calibration
        if calib and not switch("PF_PCMM_CALIB_IN"):
            os.environ["PF_PCMM_CALIB_IN"] = calib
        over = {"FIDESLIB_BTS_STC_FIRST": "2", "FIDESLIB_BTS_STC_FIRST_ROUTES": "dense",
                "FIDESLIB_BTS_STC_FIRST_STAGED_ONLY": switch("PF_PCMM_STAGED_ONLY", "1"), **over}
    visible = switch("CUDA_VISIBLE_DEVICES", "")
    env.export_env(a.device, chain="n32", CKKS_COMPLEX="1", **over)
    if a.fake or keep_visible:
        os.environ["CUDA_VISIBLE_DEVICES"] = "" if a.fake else visible
    a.configs = a.configs or plan_configs(a.plan, configs)
    if a.capture:
        os.environ["FHE_GRAPH_DIR"] = a.capture
    return over


# ── the CPU twin ──
def twin(d, over, blocked=True, extra=()):
    """The fake session on geometry `d` (the capture's, or the planned run's recorder), with the rotation steps of the
    prefill layouts and `extra`: (inf, session)."""
    from perseus.impl import fakecap
    from perseus.impl.blocked import Blocks, blocked_rot_steps
    from perseus.impl.layout import ladder_radix_bits, ladder_radix_steps
    from perseus.impl.pcmm import rot_steps as pcmm_rot_steps
    from perseus.impl.prefill import diag_rot_steps, prefill_rot_steps
    from perseus.runner import env
    bits = ladder_radix_bits()
    rot = prefill_rot_steps(d) | diag_rot_steps(d) | fakecap.GPT2_BAND | set(extra)
    if pcmm():
        rot |= pcmm_rot_steps()
    if blocked:
        rot |= blocked_rot_steps(Blocks(d, int(switch("PF_NCH", "512"))), bits)
    if bits >= 2:
        rot |= ladder_radix_steps(d, bits)
    fakecap.session_env(env.ENV, {"CKKS_COMPLEX": "1", **over})
    _, inf = fakecap.make_session(d, rot)
    return inf, fakecap.FakeSession(inf)


def start_capture(a, model):
    """--capture: the graphs under a.capture, --structure-only without magnitudes."""
    if not a.capture:
        return
    from perseus.impl.magtape import save_rot_steps
    model.set_capture(a.capture)
    save_rot_steps(a.capture, model.inf.fhe.loaded_rot_steps)
    if a.structure_only:
        model.inf.fhe.magnitude_suppressed = True


def prepare_engines(model):
    """The matmul services' twins, set up before the forward; returns the CCMM's (None: blocked attention)."""
    dim = model.rt.dims.dim
    if pcmm():
        from perseus.impl.pcmm import engine
        engine(model.rt).prepare(dim)
    if switch("PF_ATTN", "") != "ccmm":
        return None
    from perseus.impl.ccmm import engine as ccmm_engine
    ce = ccmm_engine(model.rt)
    ce.prepare(dim)
    return ce


# ── the compiled run ──
def say(m):
    print(m, flush=True)


def planned_args(a, name, config=None):
    """What a planned run takes from the command line: (positional after the model, keyword)."""
    from perseus import _pc
    from perseus.runner.planned import plan_config
    config = plan_config(a.plan, a.graphs) if config is None else config
    keys = _pc.KeySource.generate([], conj=True, layout=a.key_layout)
    work = a.work_dir or os.path.join(switch("PC_WORK_DIR", "/tmp"), f"{name}_{os.getpid()}")
    return (resolve(a.plan), config, keys), {"work_dir": work, "pt_rows": a.pt_rows, "stc_cache": a.stc_cache,
                                             "check_meta": getattr(a, "check_meta", False), "log": say}


def free_gb(run):
    return run.fhe.mem_info()[0] / 2 ** 30


@dataclasses.dataclass
class Sites:
    """A compiled run's refreshes: planned sites, matmul finishes and the ciphertexts those refresh."""
    refreshes: int
    finishes: int
    outputs: int

    @property
    def total(self):
        return self.refreshes + self.outputs


def sites(run):
    progs = [run.progs[lab] for lab in run.labels]
    return Sites(sum(p.n_bootstraps for p in progs), *(sum(p.n_finishes[i] for p in progs) for i in (0, 1)))


@dataclasses.dataclass
class Forward:
    """One timed forward: every block issued, the device drained."""
    wall: float
    info: list                  # each block's record (PlannedPrefill.run's on_block)
    free: float                 # device memory left, GiB

    @property
    def host(self):
        return sum(i["host_us"] for i in self.info) / 1e6

    @property
    def mismatches(self):
        return sum(i["meta_mismatches"] for i in self.info)


def forward(run, vals=None):
    """One forward on block 0's input values (default: the recorded input's), encrypted inside the clock."""
    info = []
    t0 = time.time()
    run.run(on_block=lambda b, i: info.append(i), vals=vals)
    run.fhe.device_sync()
    wall = time.time() - t0
    return Forward(wall, info, round(free_gb(run), 2))


def matmul_line(run):
    """The matmul services' counters after the runs."""
    st, cc = run.sess.pcmm_stats(), (run.sess.ccmm_stats() if run.ccmm else {})
    return (f"[pcmm] calls={st.get('calls')} linears={st.get('linears')} missing={st.get('missing')}; "
            f"[ccmm] calls={cc.get('calls')}; planned {run.sess.planned_stats()}")
