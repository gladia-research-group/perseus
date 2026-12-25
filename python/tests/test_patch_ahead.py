"""PC_PATCH_AHEAD=2 (StreamedPlannedRun._begin_next): the next token's masks staged behind each stage's issue give every
program the values and arguments the patch between the tokens gives, and no slot the running token reads is evicted or
written before it has ended. No library, no device: a store and programs that keep books."""
import types

import numpy as np
import pytest

from perseus.impl.driver import StreamedPlannedRun

N_BLOCKS, N_TOKENS = 3, 5


class Store:
    def __init__(self, slots):
        self.free, self.at, self.busy, self.writes = list(range(slots)), {}, set(), []

    def stage(self, items):
        for name, lv, v in items:
            assert (name, lv) not in self.at
            i = self.free.pop(0)
            assert i not in self.busy, "a slot the running token reads is written"
            self.at[name, lv] = (i, float(v[0]))
            self.writes.append(name)

    def evict(self, keys):
        for k in keys:
            self.free.append(self.at.pop(k)[0])


class Program:
    def __init__(self, store, log, stage, n_pts):
        self.store, self.log, self.stage = store, log, stage
        self.names, self.scalar, self.rot = [None] * n_pts, None, None
        self.inputs, self.outputs = [("x", 0, 1)], [("y", 0, 1)]

    def set_scalar(self, _nm, v): self.scalar = v
    def set_rotation(self, _nm, k): self.rot = k

    def retarget_pts(self, pairs):
        for i, nm in pairs:
            self.names[i] = nm

    def run(self, _ins, _outs, **_kw):
        got = [self.store.at[nm, 7] for nm in self.names]
        self.store.busy |= {i for i, _v in got}
        self.log.append((self.stage, tuple(v for _i, v in got), self.scalar, self.rot))
        return {"served": "eager"}


def make(argmax, tail=True, slots=64):
    """Two classes (token 0; the others), a value every token reads, one tokens 1 and 3 share, the rest a token's own."""
    log, store = [], Store(slots)
    stages = N_BLOCKS + 1 + argmax
    shared, odd = np.array([1.0]), np.array([2.0])
    records = {t: {b: types.SimpleNamespace(pts={"a": shared, "o": odd if t % 2 else np.array([50.0 + t]),
                                                 "p": np.array([100.0 * t + b])}) for b in range(stages)} for t in range(N_TOKENS)}
    classes = []
    for k in range(2):
        progs = {b: Program(store, log, (k, b), 3) for b in range(stages)}
        classes.append({"progs": progs, "ref": min(k, 1), "fixed": {}, "out": {b: [0] for b in progs},
                        "kv_in": {b: [] for b in progs}, "kv_out": {b: [] for b in progs},
                        "pt_idx": {b: [(0, "a", 7), (1, "o", 7), (2, "p", 7)] for b in progs},
                        "ref_dyn": {b: {"s": ("s", 0.5), "k": ("k", 1)} for b in progs},
                        "diffs": {t: {b: ({"s": t + b / 10}, {"k": t}) for b in progs} for t in range(N_TOKENS)}})
    run = object.__new__(StreamedPlannedRun)
    run.__dict__.update(records=records, classes=classes, class_of={t: int(t > 0) for t in range(N_TOKENS)}, n=N_BLOCKS, U=1,
                        variants={}, store=store, pt_cache=False, tail=tail, tap=None, debug=False, check_meta=False,
                        argmax_stage=argmax, _resident={}, _pt_serial=0, _ahead=None, _begun=None, session_args={"pt_slots": slots},
                        reg_out={b: [b] for b in range(stages)}, log=print)
    return run, store, log


def play(monkeypatch, mode, argmax, tail=True, order=range(N_TOKENS), slots=64):
    monkeypatch.setenv("PC_PATCH_AHEAD", mode)
    monkeypatch.delenv("PC_REMOTE_DEVICE", raising=False)
    run, store, log = make(argmax, tail, slots)
    staged = []
    for t in order:
        store.busy.clear()                 # the token before has ended: its answer was read
        _regs, info = run.token(t, None, entry=0)
        if not tail:                       # the caller runs the tail itself (a shortened model's test)
            run.classes[run.class_of[t]]["progs"][N_BLOCKS].run([0], [])
        if argmax:
            run.argmax(t)
        staged.append(info["staged"])
    return log, staged, store


@pytest.mark.parametrize("argmax", [False, True])
@pytest.mark.parametrize("tail", [True, False])
@pytest.mark.parametrize("order", [range(N_TOKENS), (0, 1, 3, 4, 2)])
def test_same_programs(monkeypatch, argmax, tail, order):
    if argmax and not tail:
        pytest.skip("no such run")
    a, sa, st_a = play(monkeypatch, "0", argmax, tail, order)
    b, sb, st_b = play(monkeypatch, "2", argmax, tail, order)
    assert a == b
    if list(order) == list(range(N_TOKENS)):
        assert sa == sb and len(st_a.writes) == len(st_b.writes)


@pytest.mark.parametrize("extra", [0, 1, 2])
def test_no_free_slots(monkeypatch, extra):
    """A store with room for one token's values and `extra` more: the stages that do not fit wait for the eviction."""
    slots = 1 + 2 * (N_BLOCKS + 1) + extra      # a token reads the shared value and at most two of its own a stage
    a, _sa, _st = play(monkeypatch, "0", False)
    b, _sb, _st = play(monkeypatch, "2", False, slots=slots)
    assert a == b
