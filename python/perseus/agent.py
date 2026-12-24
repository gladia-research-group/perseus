"""The coding agent of `perseus implement`: the user's own, through its official command line (Claude Code or Codex), signed in
with their subscription or given an API key. It writes the parts a model needs; what it wrote is judged by Perseus (`review`,
then the port's plaintext check), never by the agent."""
from __future__ import annotations

import dataclasses
import getpass
import os
import shutil
import subprocess
import sys
from pathlib import Path

from perseus.settings import switch

PROMPT = Path(__file__).with_name("implement.md")
# what judges a model: an agent's change to one of these is refused
PROTECTED = ("python/perseus/verify/", "python/perseus/commands.py", "python/perseus/agent.py", "python/perseus/implement.md",
             "python/perseus/decoder/port.py", "python/perseus/decoder/hf.py",
             "python/perseus/decoder/run_decode.py", "security/")
KEYS = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "OPENAI_API_KEY", "CODEX_API_KEY")


@dataclasses.dataclass(frozen=True)
class Connection:
    title: str
    tool: str                   # the command
    key: str | None             # the variable its API key goes in; None: the tool's own sign-in
    install: str
    login: str = ""


CONNECTIONS = {
    "claude": Connection("Claude subscription", "claude", None, "npm install -g @anthropic-ai/claude-code", "claude auth login"),
    "chatgpt": Connection("ChatGPT subscription", "codex", None, "npm install -g @openai/codex", "codex login"),
    "anthropic-key": Connection("Anthropic API key", "claude", "ANTHROPIC_API_KEY", "npm install -g @anthropic-ai/claude-code"),
    "openai-key": Connection("OpenAI API key", "codex", "CODEX_API_KEY", "npm install -g @openai/codex"),
}


def choose(name: str | None) -> Connection:
    """The connection named, or the one the user picks."""
    if name is None:
        if not sys.stdin.isatty():
            raise ValueError(f"new code is needed: say who writes it with --agent {' | '.join(CONNECTIONS)}")
        print("\nNew code is needed. Who writes it? (your account pays for its use)")
        names = list(CONNECTIONS)
        for i, n in enumerate(names, 1):
            print(f"  {i}. {CONNECTIONS[n].title}")
        pick = input("> ").strip()
        if not pick.isdigit() or not 1 <= int(pick) <= len(names):
            raise ValueError("nothing chosen")
        name = names[int(pick) - 1]
    c = CONNECTIONS[name]
    if shutil.which(c.tool) is None:
        raise ValueError(f"{c.title}: `{c.tool}` is not installed ({c.install})")
    return c


def environment(c: Connection) -> dict:
    """The agent's environment: its key (asked for if unset, kept in memory only), or none so that it signs in; no GPU."""
    env = {k: v for k, v in os.environ.items() if k not in KEYS}
    if c.key:
        key = switch(c.key) or (switch("OPENAI_API_KEY") if c.tool == "codex" else None)
        if not key and sys.stdin.isatty():
            key = getpass.getpass(f"{c.title}: ")
        if not key:
            raise ValueError(f"{c.title}: set {c.key}")
        env[c.key] = key
    env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def command(c: Connection, repo: Path, python: str) -> list[str]:
    """The agent's command line; its task comes on stdin."""
    if c.tool == "claude":
        run = [f"Bash({p} -m {m}:*)" for p in dict.fromkeys(("python", python)) for m in ("pytest", "perseus verify")]
        return ["claude", "-p", "--append-system-prompt", PROMPT.read_text(), "--permission-mode", "acceptEdits",
                "--allowedTools", ",".join(["Read", "Edit", "Write", "Glob", "Grep", *run])]
    return ["codex", "exec", "--sandbox", "workspace-write", "--cd", str(repo), "-"]


def _git(repo, *a) -> str:
    return subprocess.run(["git", *a], cwd=repo, check=True, capture_output=True, text=True).stdout


def snapshot(repo: Path) -> None:
    """The agent starts from committed code, so that its work is a diff the user can read or drop."""
    dirty = changes(repo)
    if dirty:
        raise ValueError("commit or drop these first, so that the agent's changes stand alone:\n  " + "\n  ".join(dirty))


def changes(repo: Path) -> list[str]:
    """Every tracked file that differs from the commit, and the new files among the sources (runs leave recordings and logs
    elsewhere)."""
    # -z: names as they are; a rename is its two names
    old = _git(repo, "diff", "HEAD", "--name-only", "--no-renames", "-z")
    new = _git(repo, "ls-files", "--others", "--exclude-standard", "-z", "--", "python", "security", "crates")
    return sorted({x for x in (old + new).split("\0") if x})


def review(repo: Path) -> str | None:
    """Why the agent's changes are refused before anything runs on them, or None."""
    files = changes(repo)
    if not files:
        return "nothing was changed"
    bad = [f for f in files if f.startswith(PROTECTED) or f.endswith("conftest.py") or not f.startswith("python/")]
    if bad:
        return f"only the model's own code may change, restore these: {', '.join(bad)}"
    cut = [ln for ln in _git(repo, "diff", "HEAD", "--unified=0", "--", "python/tests").splitlines()
           if ln.startswith("-") and not ln.startswith("---")]
    return f"existing tests must stay as they are; lines removed or changed:\n{chr(10).join(cut[:10])}" if cut else None


def patch(repo: Path, to: Path) -> Path:
    """The agent's changes as a patch file, new files included; the index stays as it is."""
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        env = {**os.environ, "GIT_INDEX_FILE": f"{d}/index"}
        for a in (["read-tree", "HEAD"], ["add", "-A", "--sparse", "--", *changes(repo)]):
            subprocess.run(["git", *a], cwd=repo, check=True, env=env)
        text = subprocess.run(["git", "diff", "--cached", "--binary", "HEAD"], cwd=repo, check=True, env=env, capture_output=True).stdout
    to.parent.mkdir(parents=True, exist_ok=True)
    to.write_bytes(text)
    return to


def work(c: Connection, env: dict, repo: Path, task: str) -> None:
    text = task if c.tool == "claude" else PROMPT.read_text() + "\n\n" + task
    rc = subprocess.run(command(c, repo, sys.executable), input=text, text=True, env=env, cwd=repo).returncode
    if rc:
        raise RuntimeError(f"`{c.tool}` ended with {rc}" + (f"; signed in? ({c.login})" if c.login else ""))
