"""perseus verify and run without a GPU: the security table of a key request (it fails closed) and the receipt's verdict.

  .venv/bin/python -m pytest python/tests/test_verify_cpu.py
"""
from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from perseus import _pc, config
from perseus.verify import receipt, security

BOTTOM = {"q_top": 1, "ndig": 1, "kp": 9}


def manifest(chain="n32a4"):
    cfg = config.preset("n32_gpt2_prefill")
    cfg["chain.preset"] = chain
    return json.loads(_pc.Session.key_manifest(cfg, _pc.KeySource.generate([1, 2], conj=True, layout="packed")))


@pytest.mark.parametrize("chain,bits", [("n32", 131.28), ("n32a4", 129.06), ("n32sp", 129.58), ("n32sph", 129.35)])
def test_dense_keys_of_every_chain(chain, bits):
    assert security.min_bits(security.report(manifest(chain))) == bits


def test_sparse_key_only_at_the_estimated_shape():
    m = manifest()
    m["keys"].append({"role": "enc_dense_to_sparse", "shape": {**m["keys"][0]["shape"], **BOTTOM}})
    assert security.min_bits(security.report(m)) == 129.06
    m["keys"][-1]["shape"] = m["keys"][0]["shape"]          # the sparse secret at the whole Q P: far below 128
    rows = security.report(m)
    assert rows[0]["bits"] == 0 and rows[0]["key"] == "dense to sparse"


@pytest.mark.parametrize("change", [
    lambda m: m.update(params_hash="0" * 16),
    lambda m: m["keys"].append({"role": "a_new_role", "shape": m["keys"][0]["shape"]}),
    lambda m: m["keys"][0]["shape"].update(kp=99),
    lambda m: m.update(spru={"h": 32, "n": 2, "cs_level": 0, "cs_nf": 1.0}),
])
def test_what_has_no_estimate_fails(change):
    m = copy.deepcopy(manifest())
    change(m)
    assert security.min_bits(security.report(m)) == 0


def measured(tmp_path, **kw):
    (tmp_path / "PLAN_CMD.txt").write_text("graph=x\n")
    base = dict(model="M", task="t", plan=str(tmp_path), metric="KL", timed="all", bootstraps=1, gpu_gb=10.0, switches={},
                outputs=[receipt.Output("a", True, 1e-4, [2.0, 4.0]), receipt.Output("b", True, 1e-3, [3.0])],
                manifests=[json.dumps(manifest())])
    return receipt.Measurement(**{**base, **kw})


def test_verdict(tmp_path):
    def run(spec=None, **kw):
        return receipt.judge(measured(tmp_path, **kw), spec or receipt.Spec(), "perseus run m", "GPU")
    r = run()
    assert r["pass"] and r["speed"]["seconds"] == 3.0 and r["accuracy"]["worst"] == 1e-3
    assert "PASS" in receipt.text(r) and json.loads(json.dumps(r)) == r
    assert not run(manifests=[])["pass"]                                    # no key request, no security
    assert not run(outputs=[])["pass"]
    assert not run(outputs=[receipt.Output("a", False, 1e-4, [1.0])])["pass"]
    assert not run(outputs=[receipt.Output("a", True, float("nan"), [1.0])])["pass"]
    assert not run(receipt.Spec(max_seconds=2.0))["pass"]
    assert not run(receipt.Spec(max_gpu_gb=5.0))["pass"]
    assert not run(receipt.Spec(security_bits=130))["pass"]


QWEN2 = {"model_type": "qwen2", "hidden_size": 896, "intermediate_size": 4864, "num_attention_heads": 14,
         "num_key_value_heads": 2, "hidden_act": "silu"}


def test_gaps_name_everything_missing():
    from perseus.decoder import port
    from perseus.decoder.arch import arch_of
    names = lambda c: [f"model.layers.0.{t}" for t in port.block_tensors(arch_of(c))]
    assert port.gaps(QWEN2, names(QWEN2)) == []
    # Qwen3: another model_type, query / key norms, and heads wider than its hidden size
    qwen3 = {**QWEN2, "model_type": "qwen3", "hidden_size": 1024, "num_attention_heads": 16, "head_dim": 128}
    have = [t for t in names(QWEN2) if not t.endswith(".bias")]
    got = port.gaps(qwen3, have + ["model.layers.0.self_attn.q_norm.weight", "model.layers.0.self_attn.k_norm.weight"])
    assert len(got) == 4 and "'qwen3'" in got[0] and "k_norm" in got[1] and "q_norm" in got[2] and "sizes" in got[3]
    assert port.gaps({**QWEN2, "hidden_act": "relu"}, names(QWEN2)) == ["the activation 'relu'"]
    assert len(port.gaps(QWEN2, have)) == 3


def test_gaps_see_past_the_first_block_and_the_tensors():
    from perseus.decoder import port
    from perseus.decoder.arch import arch_of
    llama = {**QWEN2, "model_type": "llama"}
    plain = [t for t in port.block_tensors(arch_of(llama))]
    names = [f"model.layers.{b}.{t}" for b in range(3) for t in plain] + ["model.norm.weight"]
    assert port.gaps(llama, names) == []
    # experts from layer 1 on, counted once
    moe = [t for t in names if not (t.startswith("model.layers.2.mlp"))] + [
        f"model.layers.2.mlp.experts.{e}.up_proj.weight" for e in range(9)]
    got = port.gaps(llama, moe)
    assert len(got) == 4 and "experts.N.up_proj.weight (in 1 of 3 layers)" in got[0] and "1 of 3 layers have none" in got[1]
    # what only the config says
    assert port.gaps({**llama, "residual_multiplier": 0.22, "attention_dropout": 0.1, "sliding_window": 4096}, names) == [
        "the setting residual_multiplier = 0.22"]
    assert port.gaps({**llama, "rope_scaling": {"rope_type": "llama3"}}, names) == []
    assert "rope_scaling" in port.gaps({**llama, "rope_scaling": {"rope_type": "yarn"}}, names)[0]
    # another kind of model: what it is made of, not what it lacks of a Llama
    got = port.gaps({"model_type": "bert", "architectures": ["BertModel"]}, ["encoder.layer.0.attention.self.query.weight",
                    "encoder.layer.0.attention.self.query.bias", "embeddings.word_embeddings.weight"])
    assert len(got) == 3 and "attention.self.query" in got[1] and not any("reads it" in g for g in got)
    assert "safetensors" in port.gaps(llama, None)[0]


def test_a_downloaded_model_needs_no_network(monkeypatch, tmp_path):
    import huggingface_hub

    from perseus.decoder import port
    from safetensors.numpy import save_file
    (tmp_path / "config.json").write_text(json.dumps(QWEN2))
    save_file({"model.norm.weight": np.ones(2, np.float32)}, tmp_path / "model.safetensors")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda _n, f: str(tmp_path / f))
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache",
                        lambda _n, f: str(tmp_path / f) if (tmp_path / f).exists() else None)
    monkeypatch.setattr(huggingface_hub, "get_safetensors_metadata", lambda _n: pytest.fail("went online"))
    assert port.headers("a/b") == (QWEN2, ["model.norm.weight"])


def test_no_network_says_so(monkeypatch, tmp_path):
    import huggingface_hub
    from huggingface_hub import errors

    from perseus.decoder import port

    def offline(*_a):
        raise errors.OfflineModeIsEnabled("offline")

    def not_cached(*_a):
        raise errors.LocalEntryNotFoundError("offline")
    (tmp_path / "config.json").write_text(json.dumps(QWEN2))
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda *_a: None)
    monkeypatch.setattr(huggingface_hub, "get_safetensors_metadata", offline)
    for fetch in (not_cached, lambda _n, f: str(tmp_path / f)):         # nothing here; the config alone
        monkeypatch.setattr(huggingface_hub, "hf_hub_download", fetch)
        with pytest.raises(ValueError, match="cannot be reached"):
            port.headers("a/b")


def test_shipped_models_outside_the_commands(capsys):
    from perseus import commands
    assert commands.main(["verify", "openai-community/gpt2"]) == 1 and commands.main(["implement", "openai-community/gpt2"]) == 1
    out = capsys.readouterr().out
    assert "examples.gpt2.run_decode" in out and "perseus implement" not in out


def test_windows_cover_the_context():
    from perseus.decoder import port
    assert port.windows(8) == [16] and port.windows(15) == [16] and port.windows(16) == [16, 128]
    assert port.windows(511) == [16, 128, 256, 384, 512]
    with pytest.raises(ValueError):
        port.windows(512)


def test_verify_reports_and_run_refuses_what_is_missing(monkeypatch, capsys):
    from perseus import commands
    from perseus.decoder import port
    from perseus.verify import models
    c = {**QWEN2, "num_hidden_layers": 2, "vocab_size": 1000}
    names = [f"model.layers.0.{t}" for t in port.block_tensors(__import__("perseus.decoder.arch", fromlist=["x"]).arch_of(c))]
    monkeypatch.setattr(port, "headers", lambda _n: (c, names))
    monkeypatch.setattr(models, "measure", lambda _r: pytest.fail("a model that is not ready ran"))
    assert commands.main(["verify", "nobody/new-model"]) == 1
    out = capsys.readouterr().out
    assert "have     architecture" in out and "missing  approximations" in out and "perseus implement nobody/new-model" in out
    assert commands.main(["run", "nobody/new-model"]) == 2
    # a part that needs code: implement builds nothing and, with nobody to ask, names the choices
    from perseus import agent
    monkeypatch.setattr(agent, "snapshot", lambda _repo: None)
    monkeypatch.setattr("sys.stdin", __import__("io").StringIO(""))
    monkeypatch.setattr(port, "headers", lambda _n: ({**c, "model_type": "new"}, names))
    monkeypatch.setattr(port, "build", lambda *_a: pytest.fail("built without an architecture"))
    assert commands.main(["implement", "nobody/new-model"]) == 2
    said = capsys.readouterr()
    assert "need new code" in said.out and all(n in said.err for n in agent.CONNECTIONS)
