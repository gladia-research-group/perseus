"""perseus-t2i: encrypted text-to-image from the command line.

The client tokenizes and embeds the prompt, draws the noise from the seed and encrypts both; the server runs the whole
pipeline under CKKS on the GPU (Gemma-2-2B text encoder -> caption -> SANA-Sprint 0.6B, 2 steps, 768 x 768: a planned
run, examples/sana/planned.py); the client decrypts the latent and decodes the image with DC-AE. --float runs the
plaintext pipeline instead: a preview in seconds, any step count.

    python -m perseus.t2i "a photo of a dog" --seed 3                 # one image (PNG under ./t2i_out)
    python -m perseus.t2i -i                                          # interactive: warm up once, then prompts
    python -m perseus.t2i "a photo of a dog" --compare                # + the plaintext image, side by side, PSNR
    python -m perseus.t2i "a red fox in the snow at dawn" --float --steps 4
    python -m perseus.t2i --list                                      # the plans

What a plan fixes. An encrypted run executes a compiled plan, cut for one prompt length (the encrypted Gemma attention
and SANA's cross-attention loop over the prompt's tokens) and one step count. A prompt of another length needs its
own plan, built once (~2 h of CPU). The warm-up happens once per process (-i serves many prompts from one warm-up,
~5 min each): the op stream recorded on the CPU twin (the PCMM weights encoded on worker threads beside it) and saved
under $SANA_SCRATCH/cli_record/<plan>, which later launches load while the code, switches and inputs match
(--no-record-cache records afresh); the programs, loaded from the plan or compiled, then kept in it; the session.
"""
from __future__ import annotations

import argparse
import contextlib
import os
import re
import sys
import time
from pathlib import Path

from perseus.settings import switch

from .encrypted import Encrypted, PromptLengthError
from .image import Decoder, FloatPipe, psnr, to_png
from .plans import list_plans, pick_plan
from .terminal import Term


def slug(prompt: str, seed: int) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", prompt.lower()).strip("-")[:48] or "image"
    return f"{s}_s{seed}"


def out_path(out: str, prompt: str, seed: int, suffix="") -> Path:
    p = Path(out)
    if p.suffix.lower() == ".png":
        return p.with_name(p.stem + suffix + p.suffix)
    return p / f"{slug(prompt, seed)}{suffix}.png"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="perseus-t2i", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="\n\n".join(__doc__.split("\n\n")[1:]))
    ap.add_argument("prompt", nargs="*", help="the prompt (quote it); several words are joined")
    ap.add_argument("-i", "--interactive", action="store_true", help="warm up once, then read prompts (':seed N', "
                    "':quit')")
    ap.add_argument("--seed", type=int, default=0, help="the noise seed (default 0)")
    ap.add_argument("--steps", type=int, default=2, help="sampling steps: 1 or 2 encrypted (a plan for each), any "
                    "with --float (default 2)")
    ap.add_argument("--res", type=int, default=768, help="image side in pixels (default 768; the plans' own)")
    ap.add_argument("--out", default="t2i_out", help="output dir, or a .png path (default ./t2i_out)")
    ap.add_argument("--float", dest="float_only", action="store_true", help="the plaintext pipeline only")
    ap.add_argument("--compare", action="store_true", help="also the plaintext image on the same noise: saved, "
                    "side by side, with the PSNR")
    ap.add_argument("--float-device", default="cpu", help="where --float / --compare run (cpu, or cuda)")
    ap.add_argument("--plan", default=None, help="a plan name (--list); default: the validated default")
    ap.add_argument("--device", type=int, default=None, help="GPU index (default: the first of "
                    "CUDA_VISIBLE_DEVICES, else 0)")
    ap.add_argument("--wait", action="store_true", help="wait for the GPU to be free instead of refusing")
    ap.add_argument("--no-save-programs", action="store_true", help="do not keep compiled programs in the plan")
    ap.add_argument("--work-dir", default=None, help="the session's work directory (default: $SANA_SCRATCH/cli_work/"
                    "<plan>, shared by every launch of the plan; give concurrent launches their own)")
    ap.add_argument("--no-record-cache", action="store_true", help="record on the CPU twin even when a saved record "
                    "matches, and do not save one")
    ap.add_argument("--list", action="store_true", help="the plans and their measurements")
    a = ap.parse_args(argv)

    if a.list:
        list_plans()
        return 0
    prompt = " ".join(a.prompt).strip()
    if not prompt and not a.interactive:
        ap.error("a prompt, or -i")

    # before numpy / torch / any sana module: THP off (the twin's record), quiet hubs, the plan's switches
    with contextlib.suppress(Exception):
        import ctypes
        ctypes.CDLL(None, use_errno=True).prctl(41, 1, 0, 0, 0)     # PR_SET_THP_DISABLE
    os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("DIFFUSERS_VERBOSITY", "error")
    # 4x the driver's launch queues (~1022 -> 4094 pending launches per device): the eager two-GPU issue fills one
    # device while the other drains (11-24 ABBA: -6.6 % on 2 GPUs, 1 GPU unchanged)
    os.environ.setdefault("CUDA_SCALE_LAUNCH_QUEUES", "4x")
    os.environ["SANA_RES"] = str(a.res)
    plan = None if a.float_only else pick_plan(a.plan, a.steps, a.res)
    if plan is not None:
        os.environ.update(plan["env"])
        os.environ.update(plan.get("runtime_env", {}))      # the registry's run-time switches (pinned staging, finish groups)
        if a.device is None:
            vis = switch("CUDA_VISIBLE_DEVICES", "")
            a.device = int(vis.split(",")[0]) if vis.strip() else 0
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(a.device))
        from types import SimpleNamespace
        from perseus.defaults import apply_card, apply_env
        apply_env("sana")
        apply_card("sana", SimpleNamespace(device=a.device, key_layout="packed"))
    import warnings
    warnings.filterwarnings("ignore")

    out_dir = Path(a.out) if Path(a.out).suffix.lower() != ".png" else Path(a.out).parent
    term = Term(out_dir / "perseus-t2i.log")
    T = term
    from . import hf                                     # after SANA_RES

    float_pipe = None

    def get_float():
        nonlocal float_pipe
        if float_pipe is None:
            T.say(f"  loading the plaintext pipeline ({a.float_device}) ...")
            with T.quiet():
                float_pipe = FloatPipe(a.float_device)
        return float_pipe

    if a.float_only:
        def one(p, seed):
            t0 = time.time()
            with T.quiet():
                im = get_float()(p, seed, a.steps, a.res)
            path = to_png(im, out_path(a.out, p, seed, "_float"))
            T.say(f"  plaintext image ({a.steps} step(s), {time.time() - t0:.0f} s): {path}")
    else:
        T.say(f"perseus-t2i: plan {plan['name']} ({plan['steps']} steps, {plan['res']} px"
              + (f", {plan['s_per_image']:.0f} s/image, {plan['psnr_db']:.1f} dB on its prompt" if "s_per_image" in plan
                 else "") + f"); log {term.log_path}")
        if prompt and "n_tok" in plan:                    # a prompt of another length: refused before the warm-up
            from transformers import AutoTokenizer
            with T.quiet():
                tok = AutoTokenizer.from_pretrained(hf.snapshot(), subfolder="tokenizer")
            lay = hf.prompt_layout(tok, prompt)
            if lay.n_tok != plan["n_tok"]:
                ids = lay.ids[lay.n_pub:lay.n_pub + lay.n_tok]
                T.say(f"  ! this plan is cut for {plan['n_tok']}-token prompts; {prompt!r} has {lay.n_tok} ("
                      + " | ".join(tok.decode([int(t)]) for t in ids) + f"). Rephrase it to {plan['n_tok']} tokens.")
                return 2
        work = Path(a.work_dir) if a.work_dir else Path(hf.scratch("cli_work", plan["name"]))
        cache = None if a.no_record_cache else Path(switch("SANA_RECORD_DIR") or hf.scratch("cli_record", plan["name"]))
        enc = Encrypted(plan, a.device, work, T, a.wait, not a.no_save_programs, cache)
        T.say("warming up (once per process): ...")
        enc.warm_up()
        T.say(f"  prompts of {enc.n_tok} tokens; decoder loading ...")
        with T.quiet():
            dec = Decoder()

        def one(p, seed):
            try:
                lay = enc.check(p)
            except PromptLengthError as e:
                T.say(f"  ! {e}")
                return
            T.say(f"\n{p!r}  seed {seed}  [{enc.tokens(lay)}]")
            lat, secs = enc.generate(p, seed)
            t0 = time.time()
            with T.quiet():
                im = dec(lat)
            path = to_png(im, out_path(a.out, p, seed))
            T.say(f"  encrypted image: {path}  (server {secs:.0f} s, decode {time.time() - t0:.0f} s)")
            if a.compare:
                t0 = time.time()
                with T.quiet():
                    ref = get_float()(p, seed, plan["steps"], a.res)
                import numpy as np
                fp = to_png(ref, out_path(a.out, p, seed, "_float"))
                cp = to_png(np.concatenate([im, np.full((im.shape[0], 16, 3), 255.0), ref], axis=1),
                            out_path(a.out, p, seed, "_compare"))
                T.say(f"  plaintext image: {fp} ({time.time() - t0:.0f} s); side by side: {cp}; "
                      f"PSNR {psnr(im, ref):.1f} dB")

    try:
        if prompt:
            one(prompt, a.seed)
        if a.interactive:
            seed = a.seed
            T.say("\ninteractive: a prompt per line; ':seed N' sets the seed, ':quit' (or Ctrl-D) ends")
            while True:
                try:
                    line = input("prompt> ").strip()
                except EOFError:
                    break
                if not line:
                    continue
                if line in (":q", ":quit", ":exit"):
                    break
                m = re.fullmatch(r":seed\s+(-?\d+)", line)
                if m:
                    seed = int(m.group(1))
                    T.say(f"  seed {seed}")
                    continue
                one(line, seed)
    except KeyboardInterrupt:
        T.say("\ninterrupted")
        return 130
    finally:
        if not a.float_only:
            enc.close()
    return 0


from perseus.compat import moved  # noqa: E402  (earlier names)

__getattr__ = moved(__name__)


if __name__ == "__main__":
    sys.exit(main())
