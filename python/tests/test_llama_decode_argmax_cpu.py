"""run_decode --argmax (decoder/run_decode.py): the token's time and the plans that hold its stages."""
import json
from pathlib import Path
from types import SimpleNamespace

from perseus.decoder import run_decode

ROOT = Path(__file__).resolve().parents[2] / "bootstrap_placements"
PLAN = "llama31_8b_decode_ctx512_w512_kdiag_norm14"


def _run(argmax_stage):
    calls = []
    run = SimpleNamespace(argmax_stage=argmax_stage, token=lambda t, rows: (calls.append("token"), ([7, 8], {"enc_s": 0.0}))[1],
                          argmax=lambda t: (calls.append("argmax"), [9, 10])[1],
                          fhe=SimpleNamespace(device_sync=lambda: calls.append("sync")))
    return run, calls


def test_a_tokens_time_ends_with_the_device_drained():
    run, calls = _run(False)
    regs, z, info = run_decode.server_token(run, 0, [1])
    assert (regs, z) == ([7, 8], None) and calls == ["token", "sync"] and info["token_s"] >= 0


def test_the_argmax_is_in_the_tokens_time():
    run, calls = _run(True)
    regs, z, info = run_decode.server_token(run, 0, [1])
    assert (regs, z) == ([7, 8], [9, 10]) and calls == ["token", "argmax", "sync"] and info["token_s"] >= 0


def test_the_argmax_plan_differs_in_the_loop_stages_only():
    a, b = ROOT / PLAN, ROOT / f"{PLAN}_argmax"
    for i in range(32):
        assert (a / f"block_{i}_placement.json").read_bytes() == (b / f"block_{i}_placement.json").read_bytes()
    tail = json.loads((b / "block_32_placement.json").read_text())["summary"]
    assert tail["exit_level"] <= 48 and tail["exit_deg"] == 2      # the argmax's first refresh takes 48 at most
    assert json.loads((b / "block_33_placement.json").read_text())["summary"]["total_bootstraps"] == 16


def test_the_argmax_stage_is_the_window_plans():
    # its refreshes hold a winner from any of the vocabulary's ciphertexts (ids past 65,536)
    a, b = (json.loads((ROOT / p / "block_33_placement.json").read_text())
            for p in (PLAN + "_argmax", "llama31_8b_decode_ctx512_w512"))
    assert a["correction_factor"] == b["correction_factor"] and a["placements"] == b["placements"]
