"""The K/V caches a block keeps between tokens: real groups and lanes, or complex buckets."""
from __future__ import annotations

from perseus.settings import switch

from .. import kv_homes


def v_fold(d) -> int:
    """KV_V_FOLD=<P>: the V buckets kept summed over the P-block score period, P token groups (P t keys at most;
    Llama-3.1-8B at 512 keys: 64 groups of 8). Pair j's scores are the block-0 ones rotated by 2 j tH, which on scores of
    period Gp only matters mod Gp, and every Gp of at most P groups divides P: buckets j and j + P / 2 are only ever
    read summed, so P / 2 sums are stored and the push writes them with one product each. 0 (default): d_head / 2
    buckets."""
    v = int(switch("KV_V_FOLD", "0") or 0)
    if not v:
        return 0
    if d.d_head_real != d.d_head or d.d_head * d.tH != d.N:
        raise ValueError(f"KV_V_FOLD: head width {d.d_head_real} of {d.d_head}: every feature block must hold a real dimension")
    if v & (v - 1) or not 2 <= v <= d.d_head:
        raise ValueError(f"KV_V_FOLD={v}: a power of two from 2 to the head width {d.d_head}")
    return 0 if v == d.d_head else v


class KVCache:
    """One block's caches: K accumulated t tokens per group ciphertext, V scattered over
    d_head lane ciphertexts (cachemir_kv_cache.cu)."""

    def __init__(self, d_head: int):
        self.k_groups = []
        self.v_lanes = [None] * d_head
        self.k_count = 0
        self.v_count = 0

    def reset(self):
        self.k_groups.clear()
        self.v_lanes = [None] * len(self.v_lanes)
        self.k_count = self.v_count = 0

    def cts(self, prefix: str):
        """(ciphertexts, slot keys) of everything the cache holds: the residency ring parks
        them in the pinned KV arena between blocks (driver/model.py)."""
        cts, keys = [], []
        for i, g in enumerate(self.k_groups):
            cts.append(g); keys.append(f"{prefix}k.{i}")
        for i, v in enumerate(self.v_lanes):
            if v is not None:
                cts.append(v); keys.append(f"{prefix}v.{i}")
        return cts, keys


class ComplexKVCache:
    """The cachemir_complex caches (cachemir_complex_kv_cache.cu): K groups paired into
    complex buckets (group 2c on the real axis, 2c+1 on the imaginary axis; up to two real
    groups pending), V lanes paired into d_head/2 buckets (lane 2p real, 2p+1 imaginary)."""

    def __init__(self, d_head: int, centre: bool = False, shift=None, fold: int = 0):
        self.k_buckets = []
        self.k_pend = []
        # the level the V states are pushed and kept at, 0 = the refresh's own (a planned run: driver.v_state_levels)
        self.v_level = 0
        # the period the V buckets are summed over (v_fold; 0: one bucket per lane pair)
        self.v_fold = int(fold)
        self.v_buckets = [None] * ((self.v_fold or d_head) // 2)
        # reference-key centring: every key is pushed minus key 0, held in k_ref (token lane 0) from the first token
        self.centre = centre
        self.k_ref = None
        # (mask key, slot vector): the public biases of K, V and Q, added to the push's payload after its refresh
        # (token lanes 0, 1 and 2)
        self.bias = None
        # SoftmaxCfg.shift_vec: (name, slot vector) of the public vector every key is pushed minus (shift_slots)
        self.shift = shift
        if centre and shift is not None:
            raise ValueError("a K cache is centred on key 0 or shifted by a public vector, not both")
        self.k_count = 0
        self.v_count = 0

    def reset(self):
        self.k_buckets.clear(); self.k_pend.clear()
        self.v_buckets = [None] * len(self.v_buckets)
        self.k_ref = None
        self.k_count = self.v_count = 0

    def cts(self, prefix: str):
        cts, keys = [], []
        for i, g in enumerate(self.k_buckets):
            cts.append(g); keys.append(f"{prefix}{kv_homes.K_BUCKET}{i}")
        for i, g in enumerate(self.k_pend):
            cts.append(g); keys.append(f"{prefix}kp.{i}")
        for i, v in enumerate(self.v_buckets):
            if v is not None:
                cts.append(v); keys.append(f"{prefix}vb.{i}")
        if self.k_ref is not None:
            cts.append(self.k_ref); keys.append(f"{prefix}kref")
        return cts, keys
