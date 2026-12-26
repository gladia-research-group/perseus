"""Names set on the modules of earlier versions: they reach the code that moved out of the module, no other code, and
undoing it leaves nothing behind."""
import importlib
import subprocess
import sys
from unittest import mock

import numpy as np
import pytest

from perseus import compat



@pytest.mark.parametrize("old", sorted(compat.NAMES))
def test_set_and_undo(old):
    m = importlib.import_module("perseus." + old)
    for home in compat._homes(m):
        importlib.import_module(home.__name__)
    for name in sorted({*compat._table(old), *(k for k in vars(m) if not k.startswith("__"))}):
        was = getattr(m, name)
        if isinstance(was, type(sys)):
            continue
        before = {k: vars(x)[name] for k, x in list(sys.modules.items()) if k.startswith("perseus") and name in vars(x)}
        with mock.patch.object(m, name, "x"):
            assert getattr(m, name) == "x"
            assert all(vars(h)[name] == "x" for h in compat._homes(m) if vars(h).get(name, h) is was or vars(h).get(name) == "x")
        after = {k: vars(x)[name] for k, x in list(sys.modules.items()) if k.startswith("perseus") and name in vars(x)}
        assert getattr(m, name) is was and not compat._set
        assert all(after[k] is v for k, v in before.items()), name


@pytest.mark.parametrize("old,name,function", [
    ("examples.gpt2.prefill", "prefill_attention", "prefill_block_diag"),
    ("examples.gpt2.weights", "WTE", "vocab_size"),
    ("impl.prefill", "sink_only", "prefill_softmax"),
    ("impl.driver", "pv_product_name", "v_state_levels"),
])
def test_reaches_the_moved_function(old, name, function, monkeypatch):
    m = importlib.import_module("perseus." + old)
    monkeypatch.setattr(m, name, "x")
    f = getattr(m, function)
    assert getattr(f, "__wrapped__", f).__globals__[name] == "x"


def test_not_where_the_name_was_imported_from(monkeypatch):
    from perseus.impl import poly, prefill
    from perseus.impl.ops import NumpyOps
    calls = []
    monkeypatch.setattr(prefill, "im_cleanse", lambda *a, **k: (calls.append(1), poly.im_cleanse(*a, **k))[1])
    prefill.im_cleanse(NumpyOps(), np.ones(8) + 0j)
    assert calls == [1]


def test_set_twice(monkeypatch):
    from perseus.dit import in_head
    kernels = importlib.import_module("perseus.examples.sana.kernels")
    was = in_head.LA_HOIST
    with monkeypatch.context() as mp:
        mp.setattr(kernels, "LA_HOIST", "x")
        mp.setattr(kernels, "LA_HOIST", "y")
        assert in_head.LA_HOIST == "y"
    assert in_head.LA_HOIST is was and "LA_HOIST" not in vars(kernels)


def test_overridden_bert_weights():
    from perseus.examples.bert.model import BertPrefill

    class Mine(BertPrefill):
        n_layers = 2

        def __init__(self):
            self.seen = []

        def extra_linears(self):
            return []

        def weights(self, b):
            self.seen.append(b)

    m = Mine()
    m.preload()
    assert m.seen == [0, 1]


def test_what_a_module_had_imported():
    for old in compat.IMPORTED:
        m = importlib.import_module("perseus." + old)
        for name in compat._imported(old):
            assert getattr(m, name) is not None


def _run(code):
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split()


def test_reload_reads_the_switches():
    assert _run("import importlib, os, perseus.impl.prefill as p, perseus.examples.sana.kernels as k\n"
                "from perseus.dit import in_head\nfrom perseus.impl.prefill import attention\n"
                "a = p._PACK, k.LA_HOIST\nos.environ.update(PF_ATTN_PACK='3', SANA_LA_HOIST='1')\n"
                "importlib.reload(p); importlib.reload(k)\n"
                "print(*a, p._PACK, attention._PACK, k.LA_HOIST, in_head.LA_HOIST)") == "0 False 3 3 True True".split()


def test_star_import():
    assert _run("from perseus.examples.gpt2.model import *\nfrom perseus.impl.driver import *\n"
                "print(Gpt2Model.__name__, KVCache.__name__, FheOps.__name__)")[1:] == ["KVCache", "FheOps"]


def test_perseus_stays_light():
    assert _run("import sys, perseus; print('inspect' in sys.modules, 'numpy' in sys.modules)") == ["False", "False"]


def test_the_modules_that_are_gone():
    import perseus
    from perseus._paths import PKG
    old = {*compat.MODULES, *compat.NAMES, "examples.llama"}
    files = {m for m in old if (PKG / (m.replace(".", "/") + ".py")).exists() or (PKG / m.replace(".", "/") / "__init__.py").exists()}
    assert perseus._GONE == old - files


def test_threads_importing_at_once():
    code = ("import importlib, random, sys, threading\n"
            "import numpy\nfrom concurrent.futures import ThreadPoolExecutor as P\nb = threading.Barrier(8)\n"
            "def f(i):\n    b.wait()\n    return [importlib.import_module('perseus.' + m).__name__ for m in"
            " ('impl.mconv', 'impl.conv', 'impl.bconv', 'examples.defaults')]\n"
            "with P(8) as p: print(len(list(p.map(f, range(8)))))")
    for _ in range(5):
        assert _run(code) == ["8"]
