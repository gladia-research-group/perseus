"""The security of a run, from the keys that run asks for.

`report(manifest)` takes the key request of the session a run opened (`Session.key_manifest`) and gives every kind of
key in it its estimate (`keys.json`: security/results/summary.md, written by security/key_table.py). The estimates
hold for one chain's primes, so the table is keyed by the chain's params hash. It fails closed: a chain, a role or a key
shape without an estimate is a row of 0 bits, never a missing row.
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

TABLE = Path(__file__).with_name("keys.json")

# keys whose RLWE samples are under the dense main secret, at a modulus of at most Q P
DENSE = {"relin": "relinearization", "rot": "rotation", "conj": "conjugation", "enc_sparse_to_dense": "sparse to dense",
         "auto": "automorphism", "relin_level": "level relinearization", "sparse_rot": "sparse to dense, rotated"}
# keys under a sparse secret: only at the bottom shape (q0 x P'), the one that was estimated
SPARSE = {"enc_dense_to_sparse": ("dense to sparse", "sparse"), "spru_atob": ("dense to block-binary", "spru")}


def report(manifest: str | dict, table: dict | None = None) -> list[dict]:
    """[{key, count, estimate, bits}], the weakest first; `bits` 0 where no estimate covers the key."""
    m = json.loads(manifest) if isinstance(manifest, str) else manifest
    chain = (table or json.loads(TABLE.read_text()))["chains"].get(m["params_hash"])
    if chain is None:
        return [{"key": f"every key (chain {m['chain']}, params {m['params_hash']})", "count": len(m["keys"]),
                 "estimate": "none for these primes", "bits": 0.0}]
    est, n_q, n_p = chain["estimates"], chain["n_q"], chain["n_p"]
    rows = collections.Counter()

    def add(key, name, ok=True, n=1):
        rows[key, name if ok and name in est else None] += n
    for k in m["keys"]:
        role, s = k["role"], k["shape"]
        if role in DENSE:
            add(DENSE[role], "main", s["nq"] <= n_q and s["kp"] <= n_p)
        elif role in SPARSE:
            key, name = SPARSE[role]
            add(key, name, s == chain["bottom"])
        else:
            add(role, None)
    if m.get("public_key"):
        add("public key", "main")
    if m.get("spru"):
        add("SPRU bootstrapping", "main", m["spru"]["h"] == chain["spru_h"], 2 * m["spru"]["n"])
    if m.get("pcmm_t"):
        add("PCMM ring switch", "pcmm", n=len(m["pcmm_t"]))
    if m.get("ccmm"):
        add("CCMM ring switch", "ccmm")
    out = [{"key": key, "count": c, "estimate": est[name]["label"] if name else "none", "bits": est[name]["bits"] if name else 0.0}
           for (key, name), c in rows.items()]
    return sorted(out, key=lambda r: (r["bits"], r["key"]))


def min_bits(rows: list[dict]) -> float:
    return min((r["bits"] for r in rows), default=0.0)
