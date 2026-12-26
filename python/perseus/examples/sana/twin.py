"""The CPU twin's session and model for the encrypted sampler, on a dump's prompt (ref_float.py)."""
from __future__ import annotations

import json
import os

import numpy as np

from . import hf
from . import layout as L


def load_prompt(W, dumps, prompt):
    """(the dump's arrays, the float64 caption rows of BOS then the prompt's tokens) of prompt `prompt`."""
    import torch
    from . import ref as R
    z = np.load(hf.scratch(dumps, f"p{prompt}.npz"))
    sel = np.array([0] + list(range(len(z["ids"]) - hf.MAX_SEQ + 1, len(z["ids"]))))
    enc = torch.as_tensor(z["mask"][sel]).bool().clone()
    enc[0] = False
    return z, R.text_states(W, torch.as_tensor(z["gemma_out_sel"]).double(), enc, R.Approx()).numpy()


def rot_steps(text=False):
    """Every rotation the kernels take (layout.LANES lanes, NCH channels; with the text side, Gemma's layout's)."""
    from perseus.dit import depthwise, hidden
    t = L.LANES
    s = {k for k in range(-33, 34)} | depthwise.rotations(L.IMAGE)    # lanes: depthwise rows, lane sums
    s |= {m * t for m in range(-127, 128)}                            # channels: in-head, packs, windows
    s |= {t << j for j in range(15)} | {-(t << j) for j in range(15)}
    s |= {1, (1 << 15) - 1}                                           # the PCMM's
    if hidden.FOLD:
        s |= hidden.rotations()                                         # the hidden fold's sub-blocks
    if text:
        from perseus.decoder.encoder import encoder_rot_steps
        from perseus.decoder import weights as LW
        from perseus.dit import text_rows
        from .impl_text import text_store
        s |= {m * t for m in range(-255, 256)} | text_rows.rot_steps()
        s |= encoder_rot_steps(LW.llama_dims(text_store().config))
    return {x for x in s if x % L.N}


def twin(a, W, nl, z, txt):
    """The CPU twin's session and model (SanaImpl, or SanaTextImpl with --text) on the dumps' prompt; with --capture,
    the run's levers and inputs written beside the graphs (make_plan.sh's plan carries them)."""
    from perseus.runner import env
    from perseus.impl import fakecap
    from . import levers
    over = levers.runtime(a.plan, [f"AUTO_BTS_LEVEL={a.twin_limit}", *a.set])
    if a.capture:
        os.makedirs(a.capture, exist_ok=True)
        os.environ["PF_PCMM_STAMPS_OUT"] = os.path.join(a.capture, "pcmm_stamps.json")
        with open(os.path.join(a.capture, "sana_runtime.json"), "w") as f:
            json.dump({k: v for k, v in over.items() if k != "AUTO_BTS_LEVEL"}, f, indent=1, sort_keys=True)
        levers.save_capture_inputs(a.capture, a.configs, a.pcmm_calib_in)
    env.export_env(None, chain="n32", CKKS_COMPLEX="1", **over)
    fakecap.session_env(env.ENV, {"CKKS_COMPLEX": "1", **over})
    _, inf = fakecap.make_session(L.geometry()[0], rot_steps(a.text), limit=a.twin_limit, bts_out=a.twin_bts_out)
    x_in = z["noise"].astype(np.float64) * hf.scm_constants()["c_in"]
    if a.text:
        from .impl_text import SanaTextImpl
        n_pub, n_tok = int(z["n_pub"]), int(z["n_tok"])
        ids = z["ids"][:n_pub + n_tok]
        model = SanaTextImpl(inf, W, nl, None, n_pub=n_pub, prefix_ids=ids[:n_pub], core=fakecap.core,
                             n_layers=a.layers, text_layers=a.text_layers)
        model.set_prompt_ids(x_in, ids[n_pub:], txt[0], z.get("z2"))
    else:
        from .impl import SanaImpl
        model = SanaImpl(inf, W, nl, core=fakecap.core, n_layers=a.layers)
        model.set_prompt(x_in, txt[1:1 + int(z["n_tok"])], txt[0], z.get("z2"))
    if a.capture:
        model.set_capture(a.capture)
        from perseus.impl.magtape import save_rot_steps
        save_rot_steps(a.capture, inf.fhe.loaded_rot_steps)
    return model, inf
