"""Where a multi-GPU decode keeps the complete K buckets between tokens (PC_KV_HOMES).

Devices are logical indices of the run: 0 this device (the one the token runs on), 1 the remote (PC_REMOTE_DEVICE's
first GPU), 2 and up the further helpers. attention.complex_qkt sums the q.K^T scores of each device's buckets there
and adds the per-device sums on device 0; the planned driver keeps each bucket's K/V unit on its device
(driver.StreamedPlannedRun, `Session(kv_home=)`). Every other cache state (the pending K groups, the V buckets, the
reference key) stays on device 0.
"""
from __future__ import annotations


from perseus.settings import switch

# K buckets per run, the runs dealt round robin over the devices: the batching runs the head sums of 4 consecutive
# products as one launch (8 buckets under SM_QKT_SHARE, whose pairs share a product), so a run of 8 keeps each launch
# on one device
RUN = 8
# a complete K bucket's cache key: ComplexKVCache.cts names bucket c `<prefix>kb.<c>`
K_BUCKET = "kb."


def devices() -> tuple[int, ...]:
    """PC_KV_HOMES=<d>,<d>,...: the devices the K buckets are dealt over (unset, `0` or `off`: none, every state on
    device 0)."""
    v = switch("PC_KV_HOMES", "").strip()
    if v in ("", "0", "off"):
        return ()
    return tuple(int(x) for x in v.split(",") if x.strip())


def k_bucket_home(c: int, homes: tuple[int, ...]) -> int:
    """The device K bucket `c` lives on: runs of RUN buckets dealt round robin over `homes` (0 without)."""
    return homes[(c // RUN) % len(homes)] if homes else 0


def state_home(key: str, homes: tuple[int, ...]) -> int:
    """The device the cache state `key` (a ComplexKVCache.cts key without its block prefix) is kept on between tokens:
    a complete K bucket's (k_bucket_home), 0 for every other state."""
    c = key[len(K_BUCKET):]
    return k_bucket_home(int(c), homes) if key.startswith(K_BUCKET) and c.isdigit() else 0
