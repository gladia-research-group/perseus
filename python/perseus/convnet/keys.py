"""Rotation keys cut at the top limb the convs reach. The convs run near the bottom of the chain, so their keys need not hold
the limbs above; the refreshes' own steps, and every step hoisted together with one of them, keep full keys."""
from __future__ import annotations

import collections
import json

SLOTS = 1 << 15


def _full_band_steps(man, low_band):
    """The rotation steps whose manifest keys are not banded at `low_band` (the refresh routes' steps)."""
    return {int(k["step"]) % SLOTS for k in man["keys"] if k.get("role") == "rot" and k["shape"].get("q_top") != low_band}


def _rot_tops(progs, cfg):
    """{step mod N/2: (top, level, deg)} of the rotation by it that reads the highest top limb, over the compiled
    programs (the session's chain)."""
    t = {}
    for p in progs:
        for k, v in p.rot_tops(cfg).items():
            s = int(k) % SLOTS
            t[s] = max(t.get(s, (0, 0, 0)), tuple(int(x) for x in v))
    return t


def _report(man):
    """Switching-key count and bytes by role (2 x digits x (rows + specials) x N words of 4 bytes)."""
    tot, n_rot, rot_b = 0, 0, 0
    for k in man["keys"]:
        sh = k["shape"]
        b = 2 * int(sh["ndig"]) * (int(sh["nq"]) + int(sh["kp"])) * (1 << 16) * 4
        tot += b
        if k.get("role") == "rot":
            n_rot += 1
            rot_b += b
    return f"{len(man['keys'])} switching keys {tot / 2 ** 30:.2f} GiB (rotations {n_rot}: {rot_b / 2 ** 30:.2f} GiB)"


def key_source(net, layout, low_band=0, low_steps=None):
    """The keys of a network: `low_steps` (default: all its rotations) banded at the top limb `low_band` (0: every key
    full, made from the programs)."""
    from perseus import _pc
    if not low_band:
        return _pc.KeySource.generate([], conj=True, layout=layout)
    steps = [int(s) for s in net.rotations()]
    return _pc.KeySource.generate(steps, conj=True, layout=layout, low_steps=steps if low_steps is None else low_steps,
                                  low_band=low_band)


def fit_band(keys, net, progs, cfg, layout, low_band, log):
    """`key_source`'s keys, made again where the compiled programs need more: the refresh routes' steps full, the band
    the highest limb a banded step's rotation reads (at least `low_band`)."""
    from perseus import _pc
    man = json.loads(_pc.Session.key_manifest(cfg, keys, programs=progs))
    full = _full_band_steps(man, low_band)
    for grp in net.rotation_groups():   # a hoisted group with a full-band step stays full-band whole (one digit
        if grp & full:                  # layout per group)
            full |= grp
    tops = {s: t for s, t in _rot_tops(progs, cfg).items() if s not in full}
    need, at = max(((t[0], (s, t[1], t[2])) for s, t in tops.items()), default=(0, None))
    band = max(low_band, need)
    log(f"banded rotations read up to limb {need} (step, level, deg {at}; tops "
        f"{sorted(collections.Counter(t[0] for t in tops.values()).items())}): keys banded at {band}")
    if full or band != low_band:
        keys = key_source(net, layout, band, [int(s) for s in net.rotations() if int(s) % SLOTS not in full])
        man = json.loads(_pc.Session.key_manifest(cfg, keys, programs=progs))
    log(f"keys: {len(full)} model steps shared with the refresh routes (full band), {_report(man)}")
    return keys
