"""Program sets: their order, the levels their registers hold, the levels one stage hands the next."""
from __future__ import annotations


def _block_order(k):
    """Sort key of a class's program keys: blocks by number (the weight stream follows it), variant labels after."""
    return (1, 0, k) if isinstance(k, str) else (0, k, "")


def register_levels(n_regs, writes):
    """`Session(reg_levels=)`: per register the richest level any program output written to it carries (a register
    is sized for the Q rows of that level); `writes` = (program, output index, register)."""
    lv = [None] * n_regs
    for p, j, r in writes:
        l = p.outputs[j][1]
        lv[r] = l if lv[r] is None else min(lv[r], l)
    return [0 if l is None else l for l in lv]


def chain_stages(build, metas, stages):
    """`build()`'s programs once every input of each stage (stage before, stage, the names of what the one before hands
    it) enters at the level the one before leaves it: the compiler seeds a block's first input alone from the block
    before, a vocabulary of several ciphertexts hands over more. `metas`: the input levels `build` reads, completed here."""
    for _ in range(len(stages) + 1):
        progs, stale = build(), False
        for before, stage, names in stages:
            outs = [progs[before].outputs[progs[before].output_index(nm)][1:3] for nm in names]
            for (nm, lv, deg, _sf), out in zip(progs[stage].inputs, outs, strict=True):
                if (lv, deg) != tuple(out):
                    metas[stage][nm], stale = tuple(out), True
        if not stale:
            return progs
    raise RuntimeError(f"stages {[x[1] for x in stages]}: their inputs' levels do not settle")
