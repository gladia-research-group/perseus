"""perseus implement's agent step with a stand-in agent: what is refused, what is handed back, how each account connects."""
import argparse
import subprocess
from pathlib import Path

import pytest

from perseus import agent, commands


@pytest.fixture
def repo(tmp_path):
    for f, text in {"python/perseus/model.py": "a = 1\n", "python/perseus/verify/judge.py": "limit = 1\n",
                    "python/tests/test_a.py": "def test_a():\n    assert True\n", "pyproject.toml": "[project]\n"}.items():
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_text(text)
    for c in (["init", "-q"], ["add", "."], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"]):
        subprocess.run(["git", *c], cwd=tmp_path, check=True)
    return tmp_path


def test_only_model_code_is_accepted(repo):
    assert agent.review(repo) == "nothing was changed"
    (repo / "python/perseus/model.py").write_text("a = 2\n")
    with (repo / "python/tests/test_a.py").open("a") as f:
        f.write("def test_b():\n    assert True\n")
    assert agent.review(repo) is None
    with pytest.raises(ValueError, match="commit or drop"):
        agent.snapshot(repo)


@pytest.mark.parametrize("path", ["python/perseus/verify/judge.py", "python/perseus/verify/new.py", "pyproject.toml",
                                  "python/tests/conftest.py"])
def test_the_judge_is_protected(repo, path):
    (repo / path).write_text("limit = 100\n")
    assert path in agent.review(repo)


def test_an_existing_test_is_protected_even_when_staged(repo):
    (repo / "python/tests/test_a.py").write_text("def test_a():\n    pass\n")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    assert "existing tests" in agent.review(repo)


def test_connections(monkeypatch):
    for k in agent.KEYS:
        monkeypatch.setenv(k, "secret-" + k)
    for name in ("claude", "chatgpt"):          # a subscription: no key may reach the tool, it would be billed instead
        assert not set(agent.KEYS) & set(agent.environment(agent.CONNECTIONS[name]))
    for name in ("anthropic-key", "openai-key"):
        c = agent.CONNECTIONS[name]
        env = agent.environment(c)
        assert set(agent.KEYS) & set(env) == {c.key} and env["CUDA_VISIBLE_DEVICES"] == ""
        assert not any("secret" in x for x in agent.command(c, Path("."), "python"))


def stand_in(monkeypatch, verdicts, counts):
    """commands.write_code with an agent that only records its tasks."""
    from perseus.decoder import port
    tasks, verdicts, counts = [], iter(verdicts), iter(counts)
    monkeypatch.setattr(agent, "snapshot", lambda repo: None)
    monkeypatch.setattr(agent, "choose", lambda name: agent.CONNECTIONS["claude"])
    monkeypatch.setattr(agent, "work", lambda c, env, repo, task: tasks.append(task))
    monkeypatch.setattr(agent, "review", lambda repo: next(verdicts))
    monkeypatch.setattr(agent, "changes", lambda repo: ["python/perseus/model.py"])
    monkeypatch.setattr(agent, "patch", lambda repo, to: to)
    monkeypatch.setattr(port, "outputs", lambda name: [])
    monkeypatch.setattr(port, "refreshes", lambda name, tokens: next(counts))
    monkeypatch.setattr(commands, "_fresh", lambda argv, cwd: None)
    return tasks


ARGS = dict(model="m", tokens=15, max_error=1e-2, agent="claude")
PARTS = [argparse.Namespace(detail="q_norm")]


def test_a_refusal_is_handed_back(monkeypatch):
    tasks = stand_in(monkeypatch, ["the reason", None], [[7, 8]])
    commands.write_code(argparse.Namespace(**ARGS, rounds=3), PARTS)
    assert len(tasks) == 2 and "q_norm" in tasks[0] and "the reason" in tasks[1]
    with pytest.raises(RuntimeError, match="still needed"):
        commands.write_code(argparse.Namespace(**ARGS, rounds=0), [])


def test_a_slow_model_is_sent_back_until_the_last_round(monkeypatch, capsys):
    tasks = stand_in(monkeypatch, [None] * 2, [[30, 31], [9, 9]])
    commands.write_code(argparse.Namespace(**ARGS, rounds=3), PARTS)
    assert len(tasks) == 2 and "right but slow: 30.5" in tasks[1]
    tasks = stand_in(monkeypatch, [None] * 2, [[30, 31], [30, 30]])
    commands.write_code(argparse.Namespace(**ARGS, rounds=2), PARTS)        # right, so accepted, and said to be slow
    assert len(tasks) == 2 and "still slower" in capsys.readouterr().out
    stand_in(monkeypatch, [None, "broken"], [[30, 31]])
    with pytest.raises(RuntimeError, match="m_right.patch"):
        commands.write_code(argparse.Namespace(**ARGS, rounds=2), PARTS)


def test_the_kept_patch_and_what_a_round_deletes(repo):
    (repo / "python/perseus/model.py").write_text("a = 2\n")
    (repo / "python/perseus/new.py").write_text("b = 1\n")
    text = agent.patch(repo, repo / "logs/x.patch").read_text()
    assert "a = 2" in text and "new.py" in text and agent._git(repo, "diff", "--cached") == ""
    (repo / "built").mkdir()
    (repo / "built/f").write_text("x")
    (repo / "one.npy").write_text("x")
    commands._drop([str(repo / "built"), str(repo / "one.npy"), str(repo / "python/tests")], repo)
    assert not (repo / "built").exists() and not (repo / "one.npy").exists() and (repo / "python/tests/test_a.py").exists()


def test_the_prompt_names_real_switches():
    """Every switch the prompt lists is on, with that value, in the plans a port starts from."""
    import re

    from perseus.decoder.port import _logs  # noqa: F401  (the port imports)
    from perseus.decoder.window_plans import derive
    from perseus.decoder import weights as W
    dims = W.llama_dims({"model_type": "llama", "hidden_size": 4096, "intermediate_size": 14336, "num_attention_heads": 32,
                         "num_key_value_heads": 8, "num_hidden_layers": 32, "vocab_size": 128256})
    on = set(derive(dims, {"LLAMA_MLP_SPLIT": "2", "LLAMA_LMHEAD_BOTTOM": "1"})[3].split())
    named = set(re.findall(r"`([A-Z][A-Z0-9_]+=[0-9:]+)`", agent.PROMPT.read_text()))
    assert len(named) > 20 and named <= on, named - on
