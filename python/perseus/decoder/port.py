"""A decoder from its Hugging Face name to a run under a plan. `parts` lists what Perseus has of it and what is missing
(`perseus verify`, from the checkpoint's header and the files on disk); `build` makes the missing ones (`perseus implement`):

1. describe    its config and tensor names against what the decoder port can express (arch.Arch); what it cannot is
               named, all of it at once (`gaps`)
2. calibrate   the approximations fitted on public text (calibrate, then tune: every model's levers)
3. check       the whole model on the CPU twin against the plaintext one: the description and the fits, no encryption
4. plan        the window plans up to the context asked for: recordings, bootstraps, the server's argmax; compiled once

A step whose output exists is not run again. Each runs in a process of its own: a run's switches are read when the
implementation is imported."""
from __future__ import annotations

import ctypes
import dataclasses
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from perseus._paths import ASSETS, PKG, resolve

from .arch import ACTS, MODELS, SETTINGS, arch_of, block_tensors, model_dims, port_entry, slug

CHECK_TOKENS = 8
CALIBRATE = ["--T", "512", "--sm-kc-max", "512", "--sm-safety", "1.5", "--sm-err", "1e-3"]
# switches of a model's windows on top of the reference's, by layout (window_plans --set)
PLAN_SET = {"LLAMA_LMHEAD_BOTTOM": "1"}


class CannotPort(ValueError):
    """What the decoder port misses for a model, one line each."""

    def __init__(self, name, gaps):
        super().__init__(f"{name} needs parts Perseus does not have:\n" + "\n".join(f"  - {g}" for g in gaps))
        self.gaps = gaps


# config settings the port reads or gets from the reference model (its rotary frequencies), and those that change nothing at
# inference; any other one that is set is reported
READ = {"model_type", "hidden_size", "intermediate_size", "num_attention_heads", "num_key_value_heads", "num_hidden_layers", "head_dim",
        "hidden_act", "hidden_activation", "vocab_size", "bos_token_id", "tie_word_embeddings", "rms_norm_eps", "rope_theta",
        "attention_bias", "mlp_bias"}               # the biases: seen as tensors
INERT = {"architectures", "auto_map", "_name_or_path", "name_or_path", "torch_dtype", "dtype", "transformers_version", "use_cache",
         "cache_implementation", "initializer_range", "initializer_factor", "eos_token_id", "pad_token_id", "unk_token_id", "sep_token_id",
         "max_position_embeddings", "original_max_position_embeddings", "pretraining_tp", "is_decoder", "is_encoder_decoder",
         "output_attentions", "output_hidden_states", "return_dict", "use_sliding_window", "max_window_layers", "layer_types",
         "sliding_window_pattern", "_sliding_window_pattern", "output_router_logits", "router_aux_loss_coef", "aux_loss_alpha", "seq_aux",
         "quantization_config", "id2label", "label2id", "task_specific_params", "is_llama_config", "rope_interleaved"}
CONTEXT = 512                       # the longest context a port is planned for
ROPE = {None, "default", "linear", "llama3"}        # rotary types that are a change of the frequencies alone


def settings(config: dict, family: str) -> list[str]:
    """The config's settings that change the model and that nothing in the port reads."""
    out = []
    for k, v in sorted(config.items()):
        if k in READ | INERT | SETTINGS.get(family, set()) or "drop" in k or "pdrop" in k or v in (None, False, 0, [], {}, ""):
            continue
        if k in ("rope_scaling", "rope_parameters") and isinstance(v, dict) and (v.get("rope_type") or v.get("type")) in ROPE:
            continue
        if k == "sliding_window" and v >= CONTEXT or k in ("partial_rotary_factor", "rope_factor") and v == 1:
            continue
        text = json.dumps(v)
        out.append(f"the setting {k} = {text if len(text) < 60 else text[:56] + ' ...'}")
    return out


def stacks(tensors) -> tuple[dict, list[str]]:
    """({a stack of blocks: {block tensor: the layers that have it}}, the tensors outside). Numbered parts inside a block (the
    experts of a mixture) count once, as N."""
    blocks, rest = {}, []
    for t in tensors:
        m = re.match(r"(.*?)\.(\d+)\.(.+)", t)
        if m is None:
            rest.append(t)
        elif not m[3].endswith("inv_freq"):         # a buffer of old checkpoints
            blocks.setdefault(m[1], {}).setdefault(re.sub(r"(?<=\.)\d+(?=\.)", "N", m[3]), set()).add(int(m[2]))
    return blocks, sorted(rest)


def _modules(names) -> str:
    return ", ".join(sorted({re.sub(r"\.(weight|bias)$", "", n) for n in names}))


def gaps(config: dict, tensors) -> list[str]:
    """What of a checkpoint the port cannot run: [] when it can. `tensors`: its tensor names, None when they cannot be read."""
    kind = config.get("model_type")
    cls = (config.get("architectures") or ["?"])[0]
    try:
        ar, out = arch_of(config), []
    except (ValueError, KeyError):
        ar, out = None, [f"a description of {kind!r} models ({cls}) in arch.arch_of"]
    if tensors is None:
        return out + ["weights in the safetensors format: the checkpoint has none"]
    blocks, rest = stacks(tensors)
    layers = blocks.pop("model.layers", None)
    if ar is None and (layers is None or blocks):   # not a decoder of this shape: what it is made of
        if layers is not None:
            blocks["model.layers"] = layers
        out += [f"its blocks {s} ({len(set().union(*b.values()))}): {_modules(b)}" for s, b in sorted(blocks.items())]
        return out + ([f"outside the blocks: {_modules(rest)}"] if rest else [])
    if ar is None:                                  # against the plain Llama block, so that the list is complete
        try:
            ar = arch_of({**config, "model_type": "llama"})
        except (ValueError, KeyError) as e:
            return out + [f"its sizes: no {e}"]
    layers = layers or {}
    n, want = len(set().union(*layers.values())) if layers else 0, block_tensors(ar)

    def where(t):
        k = len(layers[t])
        return "" if k == n else f" (in {k} of {n} layers)"
    out += [f"block tensor {t}{where(t)}: the port has no part that uses it" for t in sorted(set(layers) - want)]
    out += [f"block tensor {t}: the port reads it and " + (f"{n - len(layers[t])} of {n} layers have none" if t in layers else
            "the checkpoint has none") for t in sorted(want) if len(layers.get(t, ())) < max(n, 1)]
    out += [f"{s} ({len(set().union(*b.values()))}): a second stack of blocks: {_modules(b)}" for s, b in sorted(blocks.items())]
    extra = [t for t in rest if t not in ("model.embed_tokens.weight", "model.norm.weight", "lm_head.weight")]
    if extra:
        out.append(f"outside the blocks: {_modules(extra)}")
    act = config.get("hidden_activation") or config.get("hidden_act")
    if act not in ACTS[ar.act]:
        out.append(f"the activation {act!r}")
    out += settings(config, kind)
    try:
        model_dims(config if not out else {**config, "model_type": "llama"})
    except (ValueError, KeyError) as e:
        out.append(f"its sizes: {e}")
    return out


def _downloaded(name: str) -> list[str] | None:
    """The tensor names of a checkpoint in the local cache, so that a downloaded model needs no network; None when it is not there."""
    from huggingface_hub import try_to_load_from_cache
    index, single = (try_to_load_from_cache(name, f) for f in ("model.safetensors.index.json", "model.safetensors"))
    if isinstance(index, str):
        with open(index) as f:
            return list(json.load(f)["weight_map"])
    if isinstance(single, str):
        from safetensors import safe_open
        with safe_open(single, "np") as f:
            return list(f.keys())
    return None


def headers(name: str) -> tuple[dict, list[str] | None]:
    """(config, tensor names) of a checkpoint, without its weights; no names when it has no safetensors."""
    if os.path.isdir(name):
        from .weights import SafetensorsStore
        st = SafetensorsStore(name)
        return st.config, list(st._where)
    from huggingface_hub import errors, get_safetensors_metadata, hf_hub_download
    offline = f"{name}: not downloaded, and Hugging Face cannot be reached"
    try:
        with open(hf_hub_download(name, "config.json")) as f:
            config = json.load(f)
    except errors.GatedRepoError:
        raise ValueError(f"{name}: ask for access on its Hugging Face page, then sign in with `hf auth login`") from None
    except errors.RepositoryNotFoundError:
        raise ValueError(f"{name}: no such model on Hugging Face, or it is private (`hf auth login`)") from None
    except (errors.LocalEntryNotFoundError, errors.OfflineModeIsEnabled):       # a kind of EntryNotFoundError: first
        raise ValueError(offline) from None
    except errors.EntryNotFoundError:
        raise ValueError(f"{name}: no config.json, so not one transformers model (a pipeline of several, or another format)") from None
    here = _downloaded(name)
    if here is not None:
        return config, here
    try:
        return config, list(get_safetensors_metadata(name).weight_map)
    except errors.NotASafetensorsRepoError:
        return config, None
    except (errors.LocalEntryNotFoundError, errors.OfflineModeIsEnabled):
        raise ValueError(offline) from None


def _small_pages():
    """No transparent huge pages in a step's process: on a fragmented host the kernel's compaction takes most of its time."""
    try:
        ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)         # PR_SET_THP_DISABLE, Linux
    except (OSError, AttributeError):
        pass


def _step(log, what, argv, env=None, logfile=None):
    t0 = time.time()
    log(f"[port] {what} ... (log: {logfile})")
    os.makedirs(os.path.dirname(logfile), exist_ok=True)
    # many small least squares: threads only contend
    e = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "NUMPY_MADVISE_HUGEPAGE": "0", **(env or {})}
    e["PYTHONPATH"] = os.pathsep.join([str(PKG.parent)] + [p for p in [e.get("PYTHONPATH")] if p])
    with open(logfile, "w") as f:
        rc = subprocess.run([sys.executable, "-m", *argv], stdout=f, stderr=subprocess.STDOUT, env=e, cwd=ASSETS,
                            preexec_fn=_small_pages).returncode
    if rc:
        tail = "".join(open(logfile).readlines()[-12:])
        raise RuntimeError(f"{what} failed ({rc}), {logfile}:\n{tail}")
    log(f"[port] {what}: {time.time() - t0:.0f} s")


def windows(tokens: int) -> list[int]:
    """The plan windows positions 1 .. `tokens` run through (window b serves the positions below b)."""
    from .window_plans import WINDOWS_BELOW
    if not 0 < tokens < max(WINDOWS_BELOW):
        raise ValueError(f"1 to {max(WINDOWS_BELOW) - 1} tokens (asked {tokens})")
    return [b for b, first in sorted(WINDOWS_BELOW.items()) if first <= tokens]


def _logs(m) -> str:
    return str(ASSETS / "logs" / "port" / slug(m.name))


def _check_of(m) -> tuple[str, str | None]:
    """Where the plaintext check's result is, next to the fits, and the digest of the fits it has to be of."""
    configs = PKG / m.configs
    return str(configs.parent / "check.json"), hashlib.sha256(configs.read_bytes()).hexdigest() if configs.exists() else None


def _checked(m) -> dict | None:
    """The plaintext check's result, when it is of the fits on disk."""
    ok, fits = _check_of(m)
    if fits is None or not os.path.exists(ok):
        return None
    with open(ok) as f:
        res = json.load(f)
    return res if res.get("fits") == fits else None


def _planned(m, b: int, layers: int) -> bool:
    """Window b's plan is whole: every block, the LM head and the encrypted argmax (a port's: marked finished too)."""
    from perseus.examples.defaults import default_windows
    d = dict(default_windows(m.windows) or []).get(b) or f"bootstrap_placements/{slug(m.name)}_decode_ctx512_w{b}"
    d = resolve(d)
    return (all(os.path.exists(f"{d}/block_{i}_placement.json") for i in range(layers + 2))
            and (m in MODELS.values() or os.path.exists(f"{d}/DONE")))


def _compiled(m, tokens: int) -> bool:
    """Every program of positions 1 to `tokens` compiled from these plans (build's last step)."""
    f = resolve(f"bootstrap_placements/{slug(m.name)}_decode_ctx512_w{max(windows(tokens))}/COMPILED")
    return os.path.exists(f) and int(Path(f).read_text()) >= tokens


@dataclasses.dataclass
class Part:
    """One thing a run needs. `by`: who makes it when missing, "implement" on its own or an "agent" that writes code."""
    what: str
    ready: bool
    detail: str
    by: str = "implement"


def parts(name: str, tokens: int) -> list[Part]:
    m = port_entry(name)
    c, tensors = headers(m.name)
    miss = gaps(c, tensors)
    if miss:
        return [Part("architecture", False, g, "agent") for g in miss] + [
            Part(w, False, "after the architecture") for w in ("approximations", "plaintext check", "bootstrap plans")]
    layers, shipped = int(c["num_hidden_layers"]), m in MODELS.values()
    out = [Part("architecture", True, f"{c['model_type']}: {layers} layers of {c['hidden_size']}, {c['num_attention_heads']} "
                f"heads, vocabulary {c['vocab_size']}")]
    fitted, ok = os.path.exists(PKG / m.configs), _checked(m)
    out.append(Part("approximations", fitted, m.configs if fitted else "not fitted"))
    out.append(Part("plaintext check", shipped or ok is not None, "shipped" if shipped else "not run on these fits" if ok is None
                    else f"largest KL {ok['max_kl']:.2g} over {ok['tokens']} tokens"))
    need = windows(tokens)
    todo = [b for b in need if not _planned(m, b, layers)]
    if not todo and not shipped and not _compiled(m, tokens):
        out.append(Part("bootstrap plans", False, f"positions 1-{tokens}: planned, not compiled yet"))
        return out
    out.append(Part("bootstrap plans", not todo, f"positions 1-{tokens}" if not todo else
                    f"missing the plans (blocks, LM head, encrypted argmax) of the windows {todo} of {need}"))
    return out


def refreshes(name: str, tokens: int) -> list[int]:
    """The bootstraps of each block, in the dearest window plan of these positions."""
    m, plans = port_entry(name), []
    layers = int(headers(m.name)[0]["num_hidden_layers"])
    from perseus.examples.defaults import default_windows
    need = windows(tokens)
    for d in (resolve(d) for b, d in default_windows(m.windows) if b in need):
        plans.append([json.load(open(f"{d}/block_{i}_placement.json"))["summary"]["total_bootstraps"] for i in range(layers)])
    return max(plans, key=sum)


def outputs(name: str) -> list[str]:
    """What `build` wrote for a model that is not shipped: made with the code of that moment, stale once the code changes."""
    import glob
    m = port_entry(name)
    if m in MODELS.values():
        return []
    root = PKG.parent.parent
    return [p for g in (os.path.dirname(str(PKG / m.configs)), _logs(m), f"{root}/bootstrap_placements/{m.windows}_ctx512_w*",
                        f"{root}/graphs/{m.windows}_ctx512_*") for p in glob.glob(g)]


def build(name: str, tokens: int, max_error: float, log=print):
    """Every part missing for a run of `tokens` positions of the model, but its architecture (`CannotPort`)."""
    from . import weights as W
    m = port_entry(name)
    c, tensors = headers(m.name)
    missing = gaps(c, tensors)
    if missing:
        raise CannotPort(m.name, missing)
    d = W.llama_dims(c)
    log(f"[port] {m.name}: {c['model_type']}, {c['num_hidden_layers']} layers of {d.dim}, {d.H_real} heads, "
        f"vocabulary {c['vocab_size']}")
    logs, layers = _logs(m), int(c["num_hidden_layers"])
    if m in MODELS.values():
        todo = [b for b in windows(tokens) if not _planned(m, b, layers)]
        if todo:
            raise RuntimeError(f"{m.name} is shipped without the encrypted argmax in its windows {todo}: "
                               "add it with decoder/make_plan.sh <graph> <plan> loop")
        return m
    configs = str(PKG / m.configs)
    if not os.path.exists(configs):
        import torch
        dev = ["--device", "cuda" if torch.cuda.is_available() else "cpu", "--model", m.name]
        base = os.path.join(logs, "calibrated.json")
        if not os.path.exists(base):
            _step(log, "calibrate", ["perseus.decoder.calibrate", *dev, *CALIBRATE, "--out", base], logfile=f"{logs}/calibrate.log")
        _step(log, "tune", ["perseus.decoder.tune", *dev, "--base", base, "--out", configs], logfile=f"{logs}/tune.log")
    # the switches the plans run under, the check's too
    over = {**PLAN_SET, **({"LLAMA_MLP_SPLIT": "2"} if W.mlp_parts_of(d, 2) else {})}
    if _checked(m) is None:
        from .window_plans import derive
        res = os.path.join(logs, "check.jsonl")
        sets = [x for kv in derive(d, over)[3].split() for x in ("--set", kv)]
        _step(log, f"check {CHECK_TOKENS} tokens against the plaintext model",
              ["perseus.decoder.run_decode", "--model", m.name, "--configs", configs, "--fake", "--fake-kl",
               "--tokens", str(CHECK_TOKENS), "--results", res, *sets], env={"CUDA_VISIBLE_DEVICES": ""}, logfile=f"{logs}/check.log")
        rows = [json.loads(x) for x in open(res)]
        worst = max(r["kl"] for r in rows)
        if len(rows) != CHECK_TOKENS or not worst <= max_error:
            raise RuntimeError(f"check: KL {worst:.3g} from the plaintext model over {len(rows)} tokens (at most {max_error:g}): "
                               f"the description or the fits are wrong, {logs}/check.log")
        ok, fits = _check_of(m)
        with open(ok, "w") as f:
            json.dump({"max_kl": worst, "tokens": len(rows), "fits": fits}, f)
        log(f"[port] check: largest KL {worst:.2g}")
    need = [b for b in windows(tokens) if not _planned(m, b, layers)]
    if need:
        sets = [x for k, v in over.items() for x in ("--set", f"{k}={v}")]
        _step(log, f"plan the windows {need}", ["perseus.decoder.window_plans", "--model", m.name, "--windows",
              ",".join(map(str, need)), "--loop", *sets], env={"PYTHON": sys.executable}, logfile=f"{logs}/plan.log")
    if need or m not in MODELS.values() and not _compiled(m, tokens):
        # every stage's levels and routes, as the device session will build them
        _step(log, f"compile {tokens} positions", ["perseus.decoder.run_decode", "--model", m.name, "--tokens", str(tokens),
              "--argmax", "--compile-only"], env={"CUDA_VISIBLE_DEVICES": ""}, logfile=f"{logs}/compile.log")
        Path(resolve(f"bootstrap_placements/{slug(m.name)}_decode_ctx512_w{max(windows(tokens))}")).joinpath("COMPILED").write_text(f"{tokens}\n")
    return m
