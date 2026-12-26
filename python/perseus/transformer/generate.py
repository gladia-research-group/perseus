"""Generation with encrypted feedback as compiled programs (impl.driver.PlannedRun): after each token's forward the
CutMax stage, the feedback embed, and block 0 entered from the fed-back ciphertext."""
from __future__ import annotations

import json
import os

from perseus.impl.driver import PlannedRun, Recorder


class GenRecorder(Recorder):
    """`Recorder` that also records the feedback stage (stage n_layers+2) after each token's CutMax: the embed of
    that token's z at the next position. The twin's own next token stays teacher-forced: only the op streams and
    plaintext values are recorded, and those do not depend on the token."""

    def token(self, t, row, argmax=True):
        blocks = super().token(t, row, argmax=True)
        m, n = self.model, self.n_layers
        z = blocks[n + 1].out
        z = list(z) if isinstance(z, (list, tuple)) else [z]
        x = m.feedback(z, t + self.first + 1)
        r = self.blocks[n + 2]
        r.x_in, r.out, r.out_names = z, x, [x.name]
        return self.blocks


def plan_overlay(plan_dir, overlay):
    """`plan_dir`'s files symlinked into `overlay` (a generation run adds its feedback stage's placement there)."""
    plan_dir = os.path.abspath(str(plan_dir))
    if not os.path.exists(os.path.join(plan_dir, "block_0_feedback_placement.json")):
        raise RuntimeError(f"{plan_dir}: generation needs block_0_feedback_placement.json "
                           "(make_plan.sh <graph> <plan> feedback)")
    os.makedirs(overlay, exist_ok=True)
    for f in os.listdir(plan_dir):
        if not os.path.lexists(os.path.join(overlay, f)):
            os.symlink(os.path.join(plan_dir, f), os.path.join(overlay, f))
    return overlay


def feedback_stub(source_plan, overlay, n, feedback_nodes):
    """The feedback stage's placement (block n+2) written into `overlay` when the plan has none: no planned refreshes,
    the code's hint fired (CutMax hands z over deep) and its closing refresh; `feedback_nodes`: the stage's recorded
    op stream."""
    fb = os.path.join(str(overlay), f"block_{n + 2}_placement.json")
    if os.path.lexists(fb):
        return
    with open(os.path.join(str(source_plan), f"block_{n + 1}_placement.json")) as fh:
        cm = json.load(fh)
    hints = [nd["output"] for nd in feedback_nodes if nd["op_type"] == "hint"]
    # the hint's input (CutMax's exit) sits past the StC-first entry: the shipped order refreshes it
    stub = {"version": cm["version"], "rules": cm["rules"], "placements": [], "hint_fire": hints,
            "hint_decisions_bound": True, "shipped_order": hints, "rescale_after": [], "sparse_slots": {},
            "correction_factor": {}, "real_route": [], "weight_levels": {}, "mask_levels": {}, "summary": {}}
    if "config" in cm:
        stub["config"] = cm["config"]
    with open(fb, "w") as fh:
        json.dump(stub, fh)


class GenerateRun(PlannedRun):
    """`PlannedRun` with the generation stages: CutMax (n_layers+1), the feedback embed (n_layers+2) and block 0
    compiled for a fed-back token (`block_0_feedback`, entered at the feedback's refresh landing). The plan dir is
    overlaid (symlinks) in the work dir, where a plan without a feedback-stage placement gets one (`prepare`)."""

    FB_VARIANT = "block_0_feedback"

    def __init__(self, recorder, plan_dir, config, keys, *, work_dir, **kw):
        n = recorder.n_layers
        labels = [f"block_{b}" for b in range(n + 3)]
        overlay = plan_overlay(plan_dir, os.path.join(work_dir, "plan"))
        self.source_plan = os.path.abspath(str(plan_dir))
        super().__init__(recorder, overlay, config, labels, keys, work_dir=work_dir,
                         variants={self.FB_VARIANT: 0}, **kw)

    def prepare(self, rows, argmax=True):
        """`PlannedRun.prepare`, after giving the overlay a feedback-stage placement when the plan has none: no
        planned refreshes, the code's hint fired (CutMax hands z over deep) and its closing refresh."""
        n = self.rec.n_layers
        if not os.path.lexists(os.path.join(str(self.plan_dir), f"block_{n + 2}_placement.json")):
            self.rec.values = self.debug
            for t in range(min(self.probe, len(rows))):
                self._record(t, rows, argmax)
            feedback_stub(self.source_plan, self.plan_dir, n, self.records[self.ref_token][n + 2].nodes)
        return super().prepare(rows, argmax)

    tfhe_chunk = 0                         # > 0: the session serves the TFHE sampler (impl/tfhe.py)

    def open_session(self, kw):
        return super().open_session({**kw, "tfhe": self.tfhe_chunk} if self.tfhe_chunk else kw)

    def setup(self, rows, argmax=False):
        super().setup(rows, argmax)
        if self.tfhe_chunk:
            from perseus.impl import tfhe
            tfhe.setup_session(self.sess)
        return self

    def feedback(self, t):
        """Issue the feedback stage on token t's CutMax output; returns the register of position t+1's input."""
        n = self.rec.n_layers
        self._run_block(n + 2, t, self._zero, self.reg[n + 1]["out"][0][1])
        return self.reg[n + 2]["out"][0][1]
