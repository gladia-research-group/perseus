"""Fill a structure-only capture with the numpy fake's exact magnitudes (perseus/impl/magtape.py), which the planner
sizes every refresh on: the same model runs the same input on the fake, each stage's tape matched to its graph."""
from __future__ import annotations

import os
import time


def export(over):
    """The switches the capture ran under, for the numpy fake; before the model's modules are imported."""
    from perseus.runner import env
    for k, v in {"CHAIN": "n32", **env.ENV, **over}.items():
        os.environ[k] = str(v)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""


def fake_session(d, graph_dir=None):
    """(fhe, inf) of the numpy fake on geometry `d`, with the capture's rotation steps (default: the fake's band)."""
    from perseus.impl import fake, magtape
    kw = {"rot_steps": magtape.load_rot_steps(graph_dir, d.N)} if graph_dir else {}
    return fake.make_fake(N=d.N, hid=d.hid, dim=d.dim, H=d.H, H_real=d.H_real, E=d.E, E_real=d.E_real,
                          complex_payload=True, **kw)


def tape(model, forward, pos=0, say=True):
    """{stage: records} of `forward()` at position `pos`, counted on stdout (`say`)."""
    from perseus.impl import magtape
    tapes = magtape.tape_stages(model, magtape.attach(model.inf.fhe, model.inf), pos)
    t0 = time.time()
    forward()
    if say:
        print(f"[mags] fake tape: {len(tapes)} stages, {sum(map(len, tapes.values()))} records, "
              f"{time.time() - t0:.0f}s", flush=True)
    return tapes


# ── CutMax sized over logit rows ──
_ROWS = {}                      # what the forked workers read


def ladder_keys(inf):
    """The all-slot ladders' radix groups CutMax rotates by (the device has their keys; the fake's band lacks the top
    ones)."""
    from perseus.impl.layout import ladder_chunks, ladder_radix_bits
    for g in ladder_chunks(1, inf.slots, ladder_radix_bits()):
        inf.fhe._rot |= {int(k) for k in g}


def tape_decode(model, rows, pos, argmax=True):
    """({stage: records} of the teacher-forced decode of `rows` at its last position `pos`, CutMax's input meta)."""
    entry, argmax_encrypted = {}, model.argmax_encrypted

    def argmax_entry(tiles, p):
        entry.setdefault("meta", tiles[0].meta)
        return argmax_encrypted(tiles, p)
    model.argmax_encrypted = argmax_entry
    tapes = tape(model, lambda: model.run_decode(rows, argmax=argmax), pos)
    model.argmax_encrypted = argmax_encrypted
    return tapes, entry.get("meta")


def _cutmax_row(i):
    """One logit row through the CutMax code on the fake (a forked worker): its tape records."""
    import numpy as np

    from perseus.impl import magtape
    from perseus.impl.fake import FakeCt
    from perseus.impl.layout import cutmax_tile_col_of_slot
    model, tapes, meta, rows = _ROWS["model"], _ROWS["tapes"], _ROWS["meta"], _ROWS["rows"]
    d, row = model.rt.dims, np.asarray(rows[i], dtype=np.float64)
    col = cutmax_tile_col_of_slot(np.arange(d.N), d.hid, d.N)            # the LM head's two tiles, packed t0 + i t1
    t1 = np.zeros(d.N)
    ok = d.N + col < row.shape[0]
    t1[ok] = row[d.N + col[ok]]
    model.argmax_encrypted([FakeCt(row[col] + 1j * t1, meta)], _ROWS["pos"])
    return [(o, p, magtape._stats(s)) for o, p, s in tapes[model.n_layers + 1]]


def cutmax_rows(model, tapes, meta, pos, path, procs):
    """The CutMax stage's records on every logit row [N, vocab] of the .npy file `path`, one list a row."""
    import multiprocessing

    import numpy as np
    _ROWS.update(model=model, tapes=tapes, meta=meta, pos=pos, rows=np.load(path, mmap_mode="r"))
    with multiprocessing.get_context("fork").Pool(procs) as pool:
        return pool.map(_cutmax_row, range(len(_ROWS["rows"])), chunksize=1)
