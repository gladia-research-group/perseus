"""The models of `perseus verify | run | implement`: the Hugging Face name of any decoder (perseus.decoder.port), or a
shipped model that is not a decoder (`SHIPPED`)."""
from __future__ import annotations

import dataclasses
import importlib

# name -> the module whose `measure(Request)` runs it and returns a receipt.Measurement
SHIPPED = {"bert": "perseus.examples.bert.verify"}
DECODER = "perseus.decoder.verify"
ALIASES = {"textattack/bert-base-uncased-SST-2": "bert"}
# shipped and planned, but run by their own command until they have a `measure`
OWN_COMMAND = {"openai-community/gpt2": "perseus.examples.gpt2.run_decode", "gpt2": "perseus.examples.gpt2.run_decode",
               "google/vit-base-patch16-224": "perseus.examples.vit.run_prefill", "openai/whisper-base.en": "perseus.asr",
               "Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers": "perseus.t2i"}


@dataclasses.dataclass
class Request:
    model: str
    inputs: int = 2                     # how many inputs the judge draws
    seed: int = 0                       # what it draws them with
    repeat: int = 1                     # timed runs per input
    device: int | None = None
    tokens: int = 15                    # a decoder: the positions run per input
    extra: list[str] = dataclasses.field(default_factory=list)      # further arguments of the model's own runner


def parts(model: str, tokens: int) -> list:
    """What a run of the model needs, each with whether Perseus has it (port.Part)."""
    from perseus.decoder import port
    model = ALIASES.get(model, model)
    if model in OWN_COMMAND:
        return [port.Part("model", True, "shipped with Perseus"),
                port.Part("this command", False, f"it runs with python -m {OWN_COMMAND[model]}, not yet with perseus run", "perseus")]
    if model not in SHIPPED:
        return port.parts(model, tokens)
    import os

    from perseus._paths import resolve
    from perseus.examples.defaults import default_plan
    d = default_plan(model, 128)
    return [port.Part("bootstrap plans", os.path.isdir(resolve(d)), d)]


def measure(req: Request):
    return importlib.import_module(SHIPPED.get(ALIASES.get(req.model, req.model), DECODER)).measure(req)
