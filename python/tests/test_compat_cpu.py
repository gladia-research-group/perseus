"""Every module, name and argument that was public in earlier versions still works (perseus/compat).

data/public_names.json, {module: {name: its parameters | null}}: `x=` has a default, `*x` / `**x` collect, `!x` is keyword-only,
`/x` positional-only."""
import importlib
import inspect
import json
import os
import subprocess
import sys

import pytest

OLD = json.load(open(os.path.join(os.path.dirname(__file__), "data", "public_names.json")))


def _binds(fn, params):
    """What of an earlier call no longer fits `fn`: every argument by position, by name, and only the required ones."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return None
    ps = [(p.rstrip("=").lstrip("/!*"), p[0] if p[0] in "/!*" else "", p.endswith("=")) for p in params.split()]
    pos, kw = [n for n, k, _ in ps if k in ("", "/")], [n for n, k, _ in ps if k == "!"]
    try:
        sig.bind(*pos, **{n: n for n in kw})
        sig.bind(*[n for n, k, _ in ps if k == "/"], **{n: n for n, k, _ in ps if k in ("", "!")})
        sig.bind(*[n for n, k, d in ps if k in ("", "/") and not d], **{n: n for n, k, d in ps if k == "!" and not d})
    except TypeError as e:
        return str(e)
    names = [n for n, p in sig.parameters.items() if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    if len(names) >= len(pos) and names[:len(pos)] != pos and not any(k == "/" for _, k, _ in ps):
        return f"the arguments were {pos}, now {names}"
    return None


@pytest.mark.parametrize("module", sorted(OLD))
def test_public_names(module):
    m = importlib.import_module(module)
    missing = [n for n in OLD[module] if not hasattr(m, n)]
    assert not missing, missing
    changed = {n: e for n, p in OLD[module].items() if p is not None and (e := _binds(getattr(m, n), p))}
    assert not changed, changed


def test_moved_module_is_the_new_one():
    """A setting changed through the old path is seen by the code."""
    import perseus.defaults
    import perseus.examples.defaults as old
    assert old is perseus.defaults and old.__spec__.name == "perseus.defaults"


def test_a_switch_set_on_an_old_module(monkeypatch):
    """Set through the old path, read by the code in its new place, and restored."""
    import perseus.dit.hidden as hidden
    import perseus.dit.in_head as in_head
    import perseus.dit.linear as linear
    import perseus.examples.sana.fold as fold
    import perseus.examples.sana.kernels as kernels
    was = in_head.LA_HOIST, hidden.FOLD
    with monkeypatch.context() as m:
        m.setattr(kernels, "LA_HOIST", "x")
        m.setattr(fold, "FOLD", "y")
        assert (in_head.LA_HOIST, kernels.LA_HOIST, hidden.FOLD, linear.FOLD) == ("x", "x", "y", "y")
    assert (in_head.LA_HOIST, hidden.FOLD) == was and linear.FOLD == was[1]


@pytest.mark.parametrize("package, module, name", [("attention", "head_pack", "_hp"), ("driver", "record", "Recorder"),
                                                   ("prefill", "switches", "_PACK")])
def test_a_name_set_on_a_split_module(package, module, name, monkeypatch):
    p = importlib.import_module(f"perseus.impl.{package}")
    m = importlib.import_module(f"perseus.impl.{package}.{module}")
    was = getattr(m, name)
    with monkeypatch.context() as mp:
        mp.setattr(p, name, "x")
        assert getattr(m, name) == getattr(p, name) == "x"
    assert getattr(m, name) is getattr(p, name) is was


def test_nothing_old_is_loaded():
    code = "import sys, perseus.commands; print([m for m in sys.modules if m.startswith('perseus.compat.')])"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    assert subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout.strip() == "[]"


def test_unknown_names_fail():
    with pytest.raises(ImportError):
        importlib.import_module("perseus.examples.no_such_model")
    with pytest.raises(AttributeError):
        importlib.import_module("perseus.examples.resnet.mux").no_such_name


def test_old_command():
    r = subprocess.run([sys.executable, "-m", "perseus.examples.sana.mirror_run", "--help"], capture_output=True, text=True,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    assert r.returncode == 0 and "--prompt" in r.stdout, r.stderr
