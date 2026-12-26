"""Mask plaintexts evicted and device pools trimmed at a block's end, under memory pressure."""
from __future__ import annotations

from perseus.settings import switch, switch_on

_EVICT = switch_on("PF_EVICT_MASKS", "1", at_import=True)
_EVICT_SITES = ("",)        # every mask: each block re-encodes at its own levels
_POOL_TRIM = switch_on("PF_POOL_TRIM", "1", at_import=True)
# PF_POOL_TRIM_BELOW_GB=x: trim the pools (a device-wide sync) only when free device memory is below x GB
_POOL_TRIM_BELOW_GB = float(switch("PF_POOL_TRIM_BELOW_GB", "1e9", at_import=True))
# PF_POOL_TRIM_EVERY=k: the trim (a device-wide sync) on every k-th block end only
_POOL_TRIM_EVERY = int(switch("PF_POOL_TRIM_EVERY", "1", at_import=True))
_trim_count = [0]
_EVICT_BELOW_GB = float(switch("PF_EVICT_BELOW_GB", "12", at_import=True))     # evict/trim only below this
# PF_EVICT_UNUSED=1: evict only the masks the block did not use (all of them below PF_EVICT_ALL_BELOW_GB)
_EVICT_UNUSED = switch_on("PF_EVICT_UNUSED", "1", at_import=True)
_EVICT_ALL_BELOW_GB = float(switch("PF_EVICT_ALL_BELOW_GB", "4", at_import=True))


def evict_block_masks(rt):
    """End of a prefill block, under memory pressure: evict mask plaintexts and trim the stream-ordered pools."""
    core = rt.ops.core
    if hasattr(core, "device_free_gb") and core.device_free_gb() >= _EVICT_BELOW_GB:
        rt._used = set()
        return 0          # re-encoding the masks costs a few %
    can = _EVICT and hasattr(rt.ops, "erase_pts")
    if _EVICT_UNUSED and can:
        n = rt.evict_unused()
        _trim_count[0] += 1
        if _POOL_TRIM and hasattr(core, "gpu_pool_trim") and core.device_free_gb() < _POOL_TRIM_BELOW_GB \
                and _trim_count[0] % _POOL_TRIM_EVERY == 0:
            core.gpu_pool_trim()
        if not hasattr(core, "device_free_gb") or core.device_free_gb() >= _EVICT_ALL_BELOW_GB:
            return n
    n = rt.evict_masks(_EVICT_SITES) if can else 0
    if _POOL_TRIM and hasattr(core, "gpu_pool_trim"):
        core.gpu_pool_trim()
    return n
