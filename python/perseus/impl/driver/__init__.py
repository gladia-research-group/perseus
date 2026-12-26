"""The model-independent driver of a primitives model: ImplModel (one session, the residency ring, the per-token
bookkeeping) and the planned runs that compile a recorded token's stream block by block (PlannedRun,
StreamedPlannedRun). Every name is importable from here."""
# ruff: noqa: F401
from .diff import _cache_keys, _canon, _sig, diff_block
from .model import ImplModel
from .planned import PlannedRun
from .plans import _v_state_levels, check_plan_windows, parse_plan_windows, plan_rot_scope, v_state_levels, window_index
from .programs import _block_order, chain_stages, register_levels
from .record import BlockRec, Recorder, record_refresh
from .streamed import StreamedPlannedRun


from perseus.compat import moved  # noqa: E402  (earlier names)

__getattr__ = moved(__name__)
