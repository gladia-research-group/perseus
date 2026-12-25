"""The plan the ResNet runs take without --plan: a run with a helper GPU (PC_REMOTE_DEVICE) keeps the one it was timed with
there, and the batch of 16, never run on two, is refused."""
from pathlib import Path

import pytest

from perseus.examples.defaults import PLANS_HANDOFF, default_plan
from perseus.examples.resnet import run as resnet
from perseus.examples.resnet18 import run as resnet18

REPO = Path(__file__).resolve().parents[2]


class Stop(Exception):
    pass


def _plan(main, module, argv, monkeypatch, remote):
    """The name of the plan `main` has chosen when it goes on to the weights."""
    import importlib
    seen = []
    weights = importlib.import_module(module.__package__ + ".weights")

    def stop(*_a, **_k):
        import sys
        f = sys._getframe(1)
        seen.append(Path(f.f_locals["a"].plan).name)
        raise Stop
    monkeypatch.setattr(weights, "state_dict", stop)
    for k in ("PC_COEFF_MANY", "PC_PATCH_AHEAD"):       # what the choice sets is undone with the test
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr("perseus.examples.defaults.apply_env", lambda _m: None)
    monkeypatch.setattr("perseus.examples.defaults.apply_card", lambda _m, _a: None)
    monkeypatch.delenv("PC_REMOTE_DEVICE", raising=False)
    if remote is not None:
        monkeypatch.setenv("PC_REMOTE_DEVICE", remote)
    with pytest.raises(Stop):
        main(argv)
    return seen[0]


@pytest.mark.parametrize("remote,r18,r20", [(None, "resnet18_imagenet", "resnet20"), ("", "resnet18_imagenet", "resnet20"),
                                            ("0", "resnet18_imagenet", "resnet20"),
                                            ("1", "resnet18_imagenet_2gpu", "resnet20_folded"),
                                            ("1,2", "resnet18_imagenet_2gpu", "resnet20_folded")])
def test_plan_by_the_number_of_gpus(monkeypatch, remote, r18, r20):
    assert _plan(resnet18.main, resnet18, ["--graphs", "--n", "1"], monkeypatch, remote) == r18
    assert _plan(resnet.main, resnet, ["--graphs", "--n", "1"], monkeypatch, remote) == r20
    assert _plan(resnet.main, resnet, ["--sign-relu", "--n", "1"], monkeypatch, remote) == "resnet20_folded"
    # a plan named on the command line stays
    assert _plan(resnet18.main, resnet18, ["--plan", "bootstrap_placements/resnet18_imagenet"], monkeypatch, remote) == "resnet18_imagenet"


def test_batch_runs_on_one_gpu(monkeypatch, capsys):
    argv = ["--batch", "16", "--n", "16"]
    assert _plan(resnet.main, resnet, argv, monkeypatch, None) == "resnet20_batch16"
    monkeypatch.setenv("PC_REMOTE_DEVICE", "1")
    with pytest.raises(SystemExit) as e:
        resnet.main(argv)
    assert e.value.code == 2 and "one GPU" in capsys.readouterr().err


def test_the_two_gpu_plans():
    for model in ("resnet", "resnet18"):
        assert (REPO / default_plan(model, one_gpu=False) / "PLAN_CMD.txt").is_file()
    assert default_plan("vit", one_gpu=False) == default_plan("vit")
    # the captures differ: the one-GPU plan does not fit the two-GPU one's graph
    cap = [(REPO / default_plan("resnet18", one_gpu=g) / "PLAN_CMD.txt").read_text() for g in (True, False)]
    assert "--pool-late --head-copies" in cap[0] and "--pool-late" not in cap[1] and "--head-copies" not in cap[1]


@pytest.mark.parametrize("remote,argv,want", [
    (None, ["--tokens", "128"], "llama31_8b_prefill128_wide_half"), ("0", ["--tokens", "128"], "llama31_8b_prefill128_wide_half"),
    ("1", ["--tokens", "128"], "llama31_8b_prefill128_wide_half"), ("1,2", ["--tokens", "128"], "llama31_8b_prefill128_wide_half"),
    (None, ["--tokens", "512"], None), ("1", ["--tokens", "512"], None),        # no default there
    (None, ["--tokens", "128", "--plan", "bootstrap_placements/llama31_8b_prefill128"], "llama31_8b_prefill128"),
])
def test_llama_prefill_plan(monkeypatch, remote, argv, want):
    from perseus.decoder import run_prefill
    from perseus.examples import defaults
    seen = []

    def stop(a):
        seen.append(a.plan and Path(a.plan).name)
        raise Stop
    monkeypatch.setattr(defaults, "apply_env", lambda _m: None)
    monkeypatch.setattr(defaults, "apply_card", lambda _m, _a: None)
    monkeypatch.setattr("perseus.runner.env.gpu_busy", lambda _d: None)
    monkeypatch.setattr("perseus.decoder.hf.text_windows", lambda *_a: stop(__import__("sys")._getframe(1).f_locals["a"]))
    monkeypatch.delenv("PC_REMOTE_DEVICE", raising=False)
    if remote is not None:
        monkeypatch.setenv("PC_REMOTE_DEVICE", remote)
    if want is None:            # refused before the text: a plan must be named
        assert run_prefill.main(argv) == 2
        return
    with pytest.raises(Stop):
        run_prefill.main(argv)
    assert seen == [want]


def test_the_llama_prefill_plans_name_their_configs():
    for plan, cfg in ((default_plan("llama_prefill", 128), "kc256w_half"), (PLANS_HANDOFF["llama_prefill"][128], "kc256s")):
        cmd = (REPO / plan / "PLAN_CMD.txt").read_text()
        assert f"llama31_8b_n32_cheb1e-5_{cfg}/configs.json" in cmd
