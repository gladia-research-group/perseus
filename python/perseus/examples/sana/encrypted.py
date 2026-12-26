"""The command line's encrypted run: one plan's planned session, warmed up once, then an image per prompt."""
from __future__ import annotations

import contextlib
import json
import os
import time
from pathlib import Path

from perseus.settings import switch

from .image import noises
from .terminal import Term


class PromptLengthError(ValueError):
    pass


class Encrypted:
    """One plan's planned session: warm up once (record on the CPU twin, programs, session), then `generate` any
    prompt of the plan's length."""

    def __init__(self, plan: dict, device: int, work_dir: Path, term: Term, wait: bool, save_programs: bool,
                 record_cache: Path | None = None):
        self.plan, self.device, self.work, self.term = plan, device, work_dir, term
        self.wait, self.save_programs, self.record_cache = wait, save_programs, record_cache

    def _args(self):
        from types import SimpleNamespace
        return SimpleNamespace(text=True, fake=False, capture=None, plan=self.plan["path"], configs=None,
                               dumps=self.plan["dumps"], prompt=self.plan.get("prompt", 0), layers=None,
                               text_layers=None, twin_limit=50, twin_bts_out=32, pcmm_calib=None, pcmm_calib_in=None,
                               set=[], image=False, device=self.device, force=False, wait_free=False,
                               work_dir=str(self.work), compile_only=False, key_layout="packed", graphs=False,
                               repeat=1)

    def warm_up(self):
        """prepare_cpu + open_gpu."""
        return self.prepare_cpu().open_gpu()

    def prepare_cpu(self):
        """The plan's model on the CPU twin, the op stream recorded (the PCMM weights encoded on worker threads
        beside it), or loaded from the record cache when the code, switches and inputs match; the programs loaded or
        compiled."""
        import torch
        T = self.term
        a = self._args()
        with T.quiet():
            from . import hf, levers
            levers.plan_inputs(a)                       # the plan's configs and PCMM calibration
            levers.runtime(a.plan, a.set)               # its PF_* levers, before impl.poly / impl.pcmm import
            if a.pcmm_calib_in:
                os.environ["PF_PCMM_CALIB_IN"] = hf.data(a.pcmm_calib_in)
            from perseus import _pc
            from perseus.runner.planned import plan_config
            from perseus.dit.nonlinear import PolyNL
            from . import ref as R
            from .planned import SanaPlannedPrefill
            from .twin import load_prompt, twin
            torch.set_grad_enabled(False)
            torch.set_num_threads(4)
            t0 = time.time()
            W = R.SanaWeights()
            nl = PolyNL(json.load(open(hf.data(a.configs))))
            z, txt = load_prompt(W, a.dumps, a.prompt)
            model, _inf = twin(a, W, nl, z, txt)
            self.hf, self.model = hf, model
            self.n_tok, self.n_pub = int(z["n_tok"]), int(z["n_pub"])
            from transformers import AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(hf.snapshot(), subfolder="tokenizer")
            keys = _pc.KeySource.generate([], conj=True, layout=a.key_layout)
            run = SanaPlannedPrefill(model, a.plan, plan_config(a.plan, False), keys, work_dir=str(self.work),
                                     log=lambda m: print(m, flush=True))
            run.save_programs = self.save_programs
        T.say(f"  model loaded ({time.time() - t0:.0f} s)")
        bars = {}

        def tick(phase, i, n):
            if phase not in bars:
                bars[phase] = T.bar({"record": "recording (CPU twin)", "compile": "programs"}[phase], n)
            b = bars[phase]
            b.update(i - b.n)
            if i == n:
                b.close()
        run.progress = tick
        t0 = time.time()
        if self.record_cache is None:
            with T.quiet():
                run.record()
        else:
            files = [hf.data(a.configs), hf.scratch(a.dumps, f"p{a.prompt}.npz")]
            recipe = os.path.join(a.plan, "PLAN_CMD.txt")          # its runtime= line
            if os.path.isfile(recipe):
                files.append(recipe)
            if switch("PF_PCMM_CALIB_IN"):
                files.append(os.environ["PF_PCMM_CALIB_IN"])
            self.record_files = files
            with T.quiet():
                loaded = run.record_cached(str(self.record_cache), files)
            if loaded:
                T.say(f"  recording loaded from {self.record_cache} ({time.time() - t0:.0f} s; recorded in "
                      f"{run.recorded_s:.0f} s)")
            else:
                T.say(f"  recorded in {run.record_s:.0f} s; saved to {self.record_cache} ({run.save_s:.0f} s) for "
                      f"the next launch")
        with T.quiet():
            run.prepare()
        loaded = run.n_loaded
        T.say(f"  {run.n_stages} programs: {loaded} loaded from the plan, {run.n_stages - loaded} compiled"
              + (" (saved to the plan for the next run)" if self.save_programs and loaded < run.n_stages else ""))
        self.run = run
        return self

    def open_gpu(self):
        """The planned session on the GPU (keys, slab, registers, PCMM service; ~1 min)."""
        T, run = self.term, self.run
        from perseus.runner.env import gpu_busy
        busy = gpu_busy(self.device)
        if busy:
            if not self.wait:
                raise SystemExit(f"perseus-t2i: GPU {self.device} has other processes ({'; '.join(busy)}); "
                                 f"--wait waits for it, --device picks another")
            T.say(f"  GPU {self.device} busy: waiting for it to be free ...")
            while gpu_busy(self.device):
                time.sleep(30)
        t0 = time.time()
        with T.quiet():
            run.setup()
            run.input_values()                          # the packing reproduces the recorded inputs (once)
        T.say(f"  session ready on GPU {self.device} ({time.time() - t0:.0f} s; "
              f"{run.fhe.mem_info()[0] / 2 ** 30:.1f} GB free)")
        self.ready = True
        return self

    def check(self, prompt: str):
        lay = self.hf.prompt_layout(self.tok, prompt)
        if lay.n_tok != self.n_tok or lay.n_pub != self.n_pub:
            raise PromptLengthError(
                f"this plan is cut for {self.n_tok}-token prompts; {prompt!r} has {lay.n_tok} "
                f"({self.tokens(lay)}). Rephrase it to {self.n_tok} tokens, or build a plan for {lay.n_tok}.")
        return lay

    def tokens(self, lay):
        ids = lay.ids[lay.n_pub:lay.n_pub + lay.n_tok]
        return " | ".join(self.tok.decode([int(t)]) for t in ids)

    def generate(self, prompt: str, seed: int):
        """The encrypted image's latent (32, g, g) and the server's seconds."""
        import numpy as np
        import torch
        lay = self.check(prompt)
        m, run, T = self.model, self.run, self.term
        ids = torch.as_tensor(lay.ids[lay.n_pub:lay.n_pub + lay.n_tok])
        rows = m.embed(ids.tolist())
        n1, n2 = noises(seed, self.hf.RES)
        x_in = n1[0].numpy().astype(np.float64) * self.hf.scm_constants()["c_in"]
        own = m.emb_rows
        m.emb_rows = rows
        try:
            vals = m.input_values(x_in, None, n2[0].numpy())
        finally:
            m.emb_rows = own
        bar = T.bar("encrypted forward", run.n_stages)
        t0 = time.time()
        with T.quiet():
            regs = run.run(vals=vals, on_block=lambda b, _i: bar.update(1))
            bar.set_postfix_str("draining the GPU")
            run.fhe.device_sync()
        bar.set_postfix_str("")
        bar.close()
        secs = time.time() - t0
        with T.quiet():
            lat = m.decrypt_latent(run.decrypt(regs))
        return lat, secs

    def close(self):
        if getattr(self, "ready", False):
            with contextlib.suppress(Exception):
                self.run.close()
