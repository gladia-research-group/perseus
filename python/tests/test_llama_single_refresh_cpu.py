"""Check the real decode CLI up to model loading, with simulated card discovery."""
import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from perseus import defaults
from perseus._paths import resolve
from perseus.decoder import argmax, config, env, hf, run_decode
from perseus.runner import env as runner_env

RTX = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
FAST = Path(resolve(defaults.LLAMA_SINGLE_REFRESH)).resolve()
OLD = Path(resolve(defaults.WINDOWS_FEW_GPUS["llama_decode"][0][1])).resolve()


def select(monkeypatch, args=(), remote="", name=RTX):
    class Selected(Exception):
        pass

    def stop(device):
        # The CLI resolves the plan and config before checking for other GPU processes.
        raise Selected

    import argparse
    parse = argparse.ArgumentParser.parse_args
    captured = []

    def record(*args, **kwargs):
        captured.append(parse(*args, **kwargs))
        return captured[-1]

    def card_info(command, **kwargs):
        assert command[-2:] == ["-i", "3"]
        if name is None:
            raise OSError("no nvidia-smi")
        from subprocess import CompletedProcess
        return CompletedProcess(command, 0, stdout=name+"\n")

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", record)
    monkeypatch.setattr(defaults, "card", lambda device: ("12.0", 95.6))
    monkeypatch.setattr(defaults.subprocess, "run", card_info)
    monkeypatch.setattr(runner_env, "gpu_busy", stop)
    monkeypatch.setattr(hf, "NAME", "meta-llama/Llama-3.1-8B")
    with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "3", "PC_REMOTE_DEVICE": remote}, clear=True):
        with pytest.raises(Selected):
            run_decode.main(["--window-tokens", "512", "--tokens", "511", "--argmax", *args])
        return captured[0]


def test_default_bundle(monkeypatch):
    a = select(monkeypatch, ["--plain-prefix", "500"])
    assert Path(a.plan).resolve() == FAST
    assert a.windows == [(512, a.plan)]
    runtime = env.plan_runtime(a.plan)
    assert {k: runtime[k] for k in ("LLAMA_QKV_FUSE", "LLAMA_OUT_FOLD", "KV_V_FOLD",
                                     "LLAMA_GATEUP_STACK", "PC_EM_EVEN")} == {
        "LLAMA_QKV_FUSE": "4", "LLAMA_OUT_FOLD": "1", "KV_V_FOLD": "64",
        "LLAMA_GATEUP_STACK": "1", "PC_EM_EVEN": "30"}
    cfg = config.load_configs(a.configs)
    assert len(cfg.softmax) == 32 and all(c.single_refresh for c in cfg.softmax)
    assert all(c.stack_c for c in cfg.act[:31]) and cfg.act[31].stack_c == 0
    assert (cfg.cutmax or argmax.config()) is not None
    counts = [json.loads((FAST / f"block_{i}_placement.json").read_text())["summary"]["total_bootstraps"]
              for i in range(34)]
    assert sum(counts[:33]) == 161 and sum(counts) == 177


@pytest.mark.parametrize("args", [("--legacy-plan",), ("--graphs",), ("--key-layout", "dense"),
                                  ("--layers", "1"), ("--packing", "cachemir"), ("--window-tokens", "1024"),
                                  ("--tokens", "512"), ("--plan", str(OLD)), ("--plan-windows", f"512:{OLD}")])
def test_existing_plan(monkeypatch, args):
    a = select(monkeypatch, args)
    assert Path(a.plan).resolve() == OLD
    assert not any(c.single_refresh for c in config.load_configs(a.configs).softmax)


@pytest.mark.parametrize("other", [{"remote": "1"}, {"name": "NVIDIA B200"}, {"name": None}])
def test_other_devices(monkeypatch, other):
    assert Path(select(monkeypatch, **other).plan).resolve() == OLD


def test_gemma_and_handoff(monkeypatch):
    assert "gemma2" in select(monkeypatch, ["--model", "gemma2_2b"]).plan
    assert defaults.default_windows("llama_decode") == defaults.WINDOWS["llama_decode"]


def test_reject_mixed_cache(monkeypatch):
    with pytest.raises(SystemExit) as exc:
        select(monkeypatch, ["--plan-windows", f"128:{OLD},512:{FAST}"])
    assert exc.value.code == 2
