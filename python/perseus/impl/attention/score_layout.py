"""The scores' slot layout: their period in tH blocks (SM_PERIODIC), the lanes the keys cover, the q.K^T masks."""
from __future__ import annotations

from ..layout import qkt_complex_odd_mask, qkt_group_mask
from .head_pack import _hp, _hp_counts


def sm_periodic(rt, kc: int) -> int:
    """The scores' period in tH blocks, Gp (0: not periodic). SM_PERIODIC=1 while every cached token fits one group
    (kc <= t): q.K^T keeps the score of (h, tok) in every tH block instead of block 0 only, so the THOR softmax and
    its head sums run on tH-periodic ciphertexts (their refreshes route sparse, the head sum needs no lane-copy
    ladder) and P.V is one product with the summed V. SM_PERIODIC=2 carries this past one group: group g's scores sit
    in every block b with b % Gp == g, Gp the power of two >= the group count."""
    ops, d = rt.ops, rt.dims
    if not getattr(ops, "sm_periodic", False) or getattr(ops, "fused_sm_den", False):
        return 0                                     # FUSED_SM_DEN=1 keeps its block-0 ladder + fold
    if _hp(rt):
        kc = _hp_counts(d, kc)[0]                    # the packed groups: the even half's count
    if kc <= d.t:
        return 1
    if getattr(ops, "sm_periodic_general", False):
        gp = 1 << ((kc + d.t - 1) // d.t - 1).bit_length()
        return gp if gp * d.tH <= d.N else 0
    return 0


def _general(rt) -> bool:
    return bool(getattr(rt.ops, "sm_periodic_general", False))


def _key_lanes(d, cfg, kc: int) -> int:
    """The lanes the attention's lane ladders cover at kc keys: cfg.key_lanes (a power of two below t) while every key
    fits it (the keys sit on lanes 0..kc-1 and every other lane of the scores, z and P is zero, so a shorter window
    sums the same), else t. Only on tH-periodic scores of one group (sm_periodic 1: SM_PERIODIC=1, or SM_PERIODIC=2 while
    Gp is 1, the same layout), so on a 512-token config the levers act at the first key_lanes positions only."""
    w = int(getattr(cfg, "key_lanes", 0) or 0) if cfg is not None else 0
    if w and w < d.t and (w & (w - 1)) == 0 and 0 < kc <= w:
        return w
    return d.t


def _gp_scope(rt, per: int):
    """SM_PERIODIC=2: the ops whose count depends on Gp run in a sub-step keyed by it, so every name a plan pins is
    the same at every cache length (one token-0 plan binds throughout; plan with FORBID_STEPS .gp)."""
    return rt.step("gp", shape=f"p{int(per)}")


def _gp_out(rt, x):
    """The sub-step's result named in the enclosing step (an identity add)."""
    return rt.ops.add(x, 0.0)


def _group_mask_item(d, num_tok: int, g: int, per: int, scale: float = 1.0):
    if per:
        key = ("qkt.gmask.p", num_tok, g) + ((int(per),) if per > 1 else ())
        build = lambda: qkt_group_mask(d, num_tok, g, periodic=per)
    else:
        key, build = ("qkt.gmask", num_tok, g), lambda: qkt_group_mask(d, num_tok, g)
    if scale == 1.0:
        return key, build
    return key + ("x", scale), lambda: scale * build()


def _odd_mask_item(d, num_tok: int, g: int, scale: float = 1.0, per: int = 0):
    key = ("qkt.gmask.c", num_tok, g) + ((int(per),) if per else ())
    build = lambda: qkt_complex_odd_mask(d, num_tok, g, per)
    if scale == 1.0:
        return key, build
    return key + ("x", scale), lambda: scale * build()
