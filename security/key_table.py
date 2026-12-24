"""Write python/perseus/verify/keys.json, the estimates `perseus run` looks a run's keys up in: the "Min" column of
results/summary.md ("Every key (current parameters)") per chain, keyed by the chain's params hash.

usage: python3 security/key_table.py   (needs the built perseus._pc: the chains' hashes and key shapes; no GPU)
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "python/perseus/verify/keys.json"
CHAINS = ("n32", "n32a4", "n32sp", "n32sph")
# KeyShape::bottom of these chains: q0 (two primes) x P' (nine), 307.636 bits (results/moduli.txt)
BOTTOM = {"q_top": 1, "ndig": 1, "kp": 9}


def summary_min():
    text = (HERE / "results/summary.md").read_text().split("## Every key (current parameters)")[1]
    out = {}
    for line in text.split("\nBefore")[0].splitlines():
        c = [x.strip() for x in line.strip("|").split("|")]
        if len(c) == 6 and c[5].startswith("**"):
            out[c[0]] = {"label": f"{c[0]} ({c[1]})", "bits": float(re.sub(r"[*]", "", c[5]))}
    return out


def main():
    from perseus import _pc, config
    rows, chains = summary_min(), {}
    for name in CHAINS:
        cfg = config.preset("n32_gpt2_prefill")
        cfg["chain.preset"] = name
        m = json.loads(_pc.Session.key_manifest(cfg, _pc.KeySource.generate([1], conj=True, layout="dense")))
        full = next(k["shape"] for k in m["keys"] if k["role"] == "rot")
        chains[m["params_hash"]] = {
            "chain": name, "n_q": full["nq"], "n_p": full["kp"],
            "bottom": {**BOTTOM, "nq": full["nq"]}, "spru_h": 64,
            "estimates": {"main": rows[f"CKKS main key, {name}"],
                          "sparse": rows["Sparse bootstrapping key (n32 family), wide error t = 181"],
                          "spru": rows["SPRU key, wide error t = 181, 63-block model"],
                          "pcmm": rows["PCMM keys"], "ccmm": rows["CCMM keys"]}}
    OUT.write_text(json.dumps({"source": "security/results/summary.md", "chains": chains}, indent=1) + "\n")
    print(f"{OUT}: {', '.join(c['chain'] for c in chains.values())}")


if __name__ == "__main__":
    main()
