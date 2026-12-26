"""A planned run's record on disk: the next launch loads it instead of running the CPU twin, while everything it is a
function of (`record_key`) is unchanged."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import pickle
import re
import shutil
import time

import numpy as np

# switches that change how a record runs, not what it records
_KEY_SKIP = {"HF_HUB_DISABLE_PROGRESS_BARS", "PERSEUS_RECORD_WORKERS",
             "PERSEUS_T2I_THREADS", "PERSEUS_T2I_PLANS", "CUDA_VISIBLE_DEVICES",
             "OMP_NUM_THREADS", "PC_WORK_DIR", "PC_STAGE_TIMES", "PC_REPLICA_LOG", "PC_REPLICA_DUMP", "PC_REMOTE_DEVICE",
             "PC_REMOTE_CHECK", "PC_REPLICA_CHECK", "PC_PER_INPUT_FAR", "PC_PT_MIRROR_ASYNC", "PC_ISSUE_ORDER"}


def _env_value(v):
    """A switch's value as the record key reads it: a file path by the file's contents (the path names the checkout:
    PF_PCMM_CALIB_IN is the plan's calibration), a directory path by nothing (what a record reads from it is keyed
    by its files: SANA_SCRATCH, HF_HOME), anything else as it is."""
    if os.sep in v and os.path.isfile(v):
        with open(v, "rb") as fh:
            return "file:" + hashlib.blake2b(fh.read(), digest_size=16).hexdigest()
    if os.sep in v and os.path.isdir(v):
        return "dir"
    return v


def record_key(n_stages, files=()):
    """What a record is a function of: the perseus package's Python and its runtime build, every environment switch
    the package names (or with the SANA_ / PF_ / FIDESLIB_ / PC_ / PLAN_ / FAKECAP_ / CKKS_ prefixes), the
    `files` (configs, PCMM calibration, the prompt's dumps) and the stage count."""
    import perseus
    pkg = os.path.dirname(os.path.abspath(perseus.__file__))
    h = hashlib.blake2b(digest_size=16)
    names = set()
    pat = re.compile(r"""(?:environ(?:\.get)?\(|environ\[|getenv\()\s*["']([A-Z][A-Z0-9_]+)["']|["']([A-Z][A-Z0-9]*_[A-Z0-9_]+)["']""")
    for root, dirs, fs in os.walk(pkg):
        dirs[:] = sorted(x for x in dirs if x != "__pycache__")
        for f in sorted(fs):
            if f.endswith(".py") or (f.startswith("_pc.") and f.endswith(".so")):
                p = os.path.join(root, f)
                with open(p, "rb") as fh:
                    b = fh.read()
                h.update(os.path.relpath(p, pkg).encode() + hashlib.blake2b(b, digest_size=16).digest())
                if f.endswith(".py"):
                    names.update(x or y for x, y in pat.findall(b.decode("utf-8", "replace")))
    pre = ("SANA_", "PF_", "FIDESLIB_", "PC_", "PLAN_", "FAKECAP_", "CKKS_")
    env = sorted((k, _env_value(v)) for k, v in os.environ.items()
                 if (k in names or k.startswith(pre)) and k not in _KEY_SKIP)
    h.update(json.dumps(env).encode())
    for p in files:
        with open(p, "rb") as fh:
            h.update(os.path.basename(p).encode() + hashlib.blake2b(fh.read(), digest_size=16).digest())
    h.update(str(int(n_stages)).encode())
    return h.hexdigest()


class RecordCache:
    """`record_cached` for a planned prefill whose `record` fills recs, pt_vals, in_names, in_metas, in_vals and its
    model's encoded linears (`model.lin._enc`)."""

    def record_cached(self, cache_dir, files=()):
        """`record`, or the one saved in `cache_dir` when its key (`record_key`: the package's code, the switches,
        `files`) matches; a fresh record is saved there for the next run. Returns True when it was loaded."""
        key = record_key(self.n_stages, files)
        if self.load_record(cache_dir, key):
            return True
        self.record()
        self.save_record(cache_dir, key)
        return False

    def save_record(self, d, key):
        """The record (each stage's stream, the stage inputs, the distinct plaintexts, the PCMM linears with their
        digit planes) under directory d: written beside it, then swapped in."""
        t0 = time.time()
        tmp, old = f"{d}.tmp{os.getpid()}", f"{d}.old{os.getpid()}"
        os.makedirs(tmp)

        def blob(name, arrays):
            out, off = [], 0
            with open(os.path.join(tmp, name), "wb") as f:
                for k, v in arrays:
                    v = np.ascontiguousarray(v)
                    v.tofile(f)
                    out.append((k, v.dtype.str, v.shape, off))
                    off += v.nbytes
                    pad = -off % 64
                    f.write(b"\0" * pad)
                    off += pad
            return out
        pts = blob("pt.bin", self.pt_vals.items())
        lins = self.model.lin._enc
        wds = blob("wd.bin", ((nm, lin.Wd) for nm, lin in lins.items()))
        bare = {}
        for nm, lin in lins.items():
            bare[nm] = copy.copy(lin)
            bare[nm].Wd = None
        meta = dict(version=1, key=key, n_stages=self.n_stages, record_s=self.record_s,
                    recs={b: (r.nodes, r.pts, r.metas, r.out_names) for b, r in self.recs.items()},
                    in_names=self.in_names, in_metas=self.in_metas, in_vals=self.in_vals, pts=pts, wds=wds, lins=bare)
        with open(os.path.join(tmp, "meta.pkl"), "wb") as f:
            pickle.dump(meta, f, protocol=5)
        with open(os.path.join(tmp, "key.txt"), "w") as f:
            f.write(key)
        if os.path.exists(d):
            os.rename(d, old)
        os.rename(tmp, d)
        shutil.rmtree(old, ignore_errors=True)
        self.save_s = time.time() - t0

    def load_record(self, d, key):
        """The record saved by `save_record` under d if its key is `key` (else False, nothing changed)."""
        from perseus.impl.driver import BlockRec
        try:
            with open(os.path.join(d, "key.txt")) as f:
                if f.read() != key:
                    return False
            t0 = time.time()
            with open(os.path.join(d, "meta.pkl"), "rb") as f:
                meta = pickle.load(f)
        except (OSError, EOFError, pickle.UnpicklingError):
            return False
        if meta.get("key") != key or meta.get("n_stages") != self.n_stages:
            return False

        def views(name, entries):
            buf = np.fromfile(os.path.join(d, name), dtype=np.uint8)
            return {k: buf[off:off + int(np.prod(shape)) * np.dtype(dt).itemsize].view(dt).reshape(shape)
                    for k, dt, shape, off in entries}
        self.pt_vals = views("pt.bin", meta["pts"])
        wd = views("wd.bin", meta["wds"])
        for nm, lin in meta["lins"].items():
            lin.Wd = wd[nm]
        self.model.lin._enc = dict(meta["lins"])
        self.recs = {}
        for b, (nodes, pts, metas, out_names) in meta["recs"].items():
            r = BlockRec(nodes, pts, {}, metas)
            r.out_names = out_names
            self.recs[b] = r
        self.in_names, self.in_metas, self.in_vals = meta["in_names"], meta["in_metas"], meta["in_vals"]
        self.recorded_s = meta["record_s"]
        self.record_s = time.time() - t0
        return True
