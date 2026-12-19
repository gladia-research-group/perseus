"""Size classes of the plaintext store: what a run stages, stage by stage or token by token, in slots of the limbs each
level needs."""


def stage_levels(sets, nq):
    """`Session(pt_levels=)` for a store any one of `sets` ({(key, level)}) fits: per row count r (nq - level) as many
    slots of at least r rows as the most keys of at least r rows one set holds (a key takes the smallest free slot it
    fits)."""
    rows = sorted({nq - lv for s in sets for _k, lv in s}, reverse=True)
    out, have = [], 0
    for r in rows:
        need = max(sum(1 for _k, lv in s if nq - lv >= r) for s in sets)
        out += [nq - r] * (need - have)
        have = max(have, need)
    return out


def store_spare(sets, nq, pt_levels, rounds=3):
    """Full-height store slots `stage_pts` needs beside the classes (`stage_levels`): a key consecutive stages share
    keeps the slot it took, which can be a larger class than a fresh placement gives it, so a later stage can find a
    class short. Replays the staging over `rounds` forwards (evict what a stage does not read, stage the rest in its
    set's order into the smallest free slot that fits, a full-height slot when none does) and returns the most
    full-height slots in use at once."""
    import bisect
    free = sorted(nq - lv for lv in pt_levels)          # rows of the free class slots
    held, prev, spare, most = {}, set(), 0, 0
    for need in list(sets) * rounds:
        for k in prev - need:
            r = held.pop(k)
            if r is None:
                spare -= 1
            else:
                bisect.insort(free, r)
        for k in need:
            if k in held:
                continue
            i = bisect.bisect_left(free, nq - k[1])
            if i < len(free):
                held[k] = free.pop(i)
            else:
                held[k] = None
                spare += 1
                most = max(most, spare)
        prev = need
    return most
