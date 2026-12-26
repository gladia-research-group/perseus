"""A network's stages on the impl driver: `ResnetImpl` runs them (`stages()`, `encode`, `logits`: network.Network, or any net
with these) as capture / plan stages on a session (the CPU twin for the capture), `ResnetPlanned` records them once and
runs the compiled programs on the device (`EncoderPlannedPrefill` with no PCMM linears: the convs are plaintext
diagonals). `twin`: the CPU twin session of a command line."""
from __future__ import annotations

import os
import time

import numpy as np

from perseus.impl.driver import ImplModel
from perseus.impl.prefill import name_inputs
from perseus.runner.planned import EncoderPlannedPrefill
from perseus.settings import switch


class ResnetImpl(ImplModel):
    def __init__(self, inf, net, *, core=None, profile=False, input_level=None):
        """`input_level`: the input encrypted at this level (the stem conv's plaintexts are encoded at its input level: a
        deep input keeps them small). A net with a `bank` (maps/stream.StreamBank): the twin's fused sums recorded as
        streamed rows."""
        super().__init__(inf, core=core, profile=profile)
        self.net, self.input_level = net, input_level
        self.n_layers = len(net.stages())
        if getattr(net, "bank", None) is not None:
            from perseus.impl.stream import stream_sum_recorder
            self.inf.mult_coeff_sum = stream_sum_recorder(self.inf)

    def prefill_stages(self, ch=None):
        def stage(b, lab, fn):
            def compute(xs):
                cap = self.enter_stage(b, 0)
                name_inputs(self.inf, xs)
                with self.rt.step(lab):
                    xs = fn(self.rt.ops, xs)
                self.exit_stage(b, cap)
                return xs
            return compute
        return [(lab, None, stage(b, lab, fn)) for b, (lab, fn) in enumerate(self.net.stages())]

    def encode(self, img):
        """The image as fresh ciphertexts (an encrypted zero plus its slot vectors)."""
        ops = self.rt.ops
        out = []
        for v in self.net.encode(img):
            zero = ops.core.encode_token_input(ops.inf, np.zeros(self.rt.dims.dim))
            if self.input_level is not None:
                ops.level_drop(zero, self.input_level)
            out.append(ops.add_pt(zero, v))
        return out

    def prefill(self, img, on_block=None):
        self.start()
        self.token_begin(0)
        xs = self.run_stages(self.encode(img), 0, self.prefill_stages(None))
        return xs, None, self.token_end(0)

    def values(self, xs):
        """The slot vectors of ciphertexts; complex for a batch (images in both parts)."""
        part = np.asarray if getattr(self.net, "batch", 1) > 1 else np.real
        return [part(self.rt.ops.decrypt_slots_complex(x)) for x in xs]

    def logits(self, xs):
        return self.net.logits(self.values(xs))


class ResnetPlanned(EncoderPlannedPrefill):
    """Each stage compiled from the previous stage's compiled exit (EncoderPlannedPrefill.prepare). `tfhe_chunk` > 0:
    the session serves the TFHE LUTs (impl/tfhe.py), `tfhe_chunk` values per switch pass. A net with a `bank`: its rows
    streamed (Session(streams=...), one weight frame: they stay in it after the first image); `tag_cache` a file for
    their tags."""
    tfhe_chunk = 0
    tag_cache = None
    model_name = "resnet"       # in the log

    @property
    def bank(self):
        return getattr(self.model.net, "bank", None)

    def linears(self):
        return {}

    def session_kw(self):
        kw = {"tfhe": self.tfhe_chunk} if self.tfhe_chunk else {}
        if self.bank is not None:
            kw.update(streams=self.bank.counts(), stream_frames=1)
        return kw

    def after_setup(self):
        if self.tfhe_chunk:
            from perseus.impl import tfhe
            tfhe.setup_session(self.sess)
        if self.bank is None:
            return
        if self.tag_cache and not os.path.exists(self.tag_cache):
            self.bank.save_tags(self.tag_cache)
        t0, nb = time.time(), 0
        for name in self.bank.counts():
            rows = self.bank.coeff_rows(name)
            nb += rows.nbytes
            self.sess.stream_weights(name, rows)
            del rows
        self.sess.stream_order([self.progs[lab] for lab in self.labels])
        self.log(f"[{self.model_name}] streamed rows {nb / 2 ** 30:.2f} GiB ({sum(self.bank.counts().values())} rows, "
                 f"{len(self.bank.counts())} convs) pinned in {time.time() - t0:.1f}s")

    def input_values(self, img):
        return self.model.net.encode(img)

    def values(self, regs):
        part = np.asarray if getattr(self.model.net, "batch", 1) > 1 else np.real
        return [part(v) for v in self.decrypt(regs)]

    def logits(self, regs):
        return self.model.net.logits(self.values(regs))


def twin(a, net, **kw):
    """The CPU twin session (perseus.impl.fakecap) and the model on it; `kw`: ResnetImpl's. The command line `a`:
    `set` KEY=VALUE switches, `plan`, `twin_limit`, `twin_bts_out`, `capture` (write the stage graphs), `structure_only`."""
    from perseus.impl import fakecap
    from perseus.impl.layout import Dims
    from perseus.runner import env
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
    model = ResnetImpl(inf, net, core=fakecap.core, **kw)
    if a.capture:
        model.set_capture(a.capture)
        from perseus.impl.magtape import save_rot_steps
        save_rot_steps(a.capture, inf.fhe.loaded_rot_steps)
        inf.fhe.magnitude_suppressed = a.structure_only     # the planner reads the twin's magnitudes
    return model


def work_dir(a, name):
    return a.work_dir or os.path.join(switch("PC_WORK_DIR", "/tmp"), f"{name}_{os.getpid()}")
