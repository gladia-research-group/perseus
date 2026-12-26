"""What the runners of a one-token-a-step decode (GPT-2, its generation, Whisper's decoder, the served decode) do
alike: the plan's switches in the environment, the CPU twin the op stream is recorded on, the compiled run's Config."""
from __future__ import annotations

PRESET = "n32_gpt2_decode"


def arm(plan, packing, sets=(), device=None, chain="n32", complex_payload=True):
    """Export the plan's runtime switches (its landing-bound bootstrap levers), `sets` KEY=VALUE over them. Returns
    them. GPT2_PACKING is only read back by the plan contract: a plan cut under one packing must not load under the
    other."""
    from perseus.runner import env
    over = {**env.plan_runtime(plan, chain), "GPT2_PACKING": packing, **dict(kv.split("=", 1) for kv in sets)}
    env.export_env(device, chain=chain, CKKS_COMPLEX="1" if complex_payload else "0", **over)
    return over


def twin(d, over, chain="n32", complex_payload=True, extra=()):
    """The fake session on geometry `d` with the decode's rotation steps and `extra`: its inference handle."""
    from perseus.impl import fake, fakecap
    from perseus.runner import env
    fakecap.session_env(env.ENV, {"CKKS_COMPLEX": "1" if complex_payload else "0", **over}, chain, complex_payload)
    band, _ = fake.make_fake(N=d.N, hid=d.hid, dim=d.dim, H=d.H, H_real=d.H_real, E=d.E, E_real=d.E_real)
    _, inf = fakecap.make_session(d, set(band.loaded_rot_steps) | fakecap.GPT2_BAND | set(extra))
    return inf


def run_config(plan, chain="n32", graphs=True):
    """The planned decode's Config: the preset under the plan's runtime; `graphs=False`: every block replayed eagerly."""
    from perseus import config as pcfg
    cfg = pcfg.plan_runtime(plan, chain, base=pcfg.preset(PRESET))
    if not graphs:
        cfg["exec.use_graphs"] = False
    return cfg
