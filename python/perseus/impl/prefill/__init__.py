"""Prefill: a T-token prompt through the decode kernels, 2t tokens per complex ciphertext.

Chunk k fills lanes l < t (token k t + l, feature i at slot i t + l); ciphertext c carries chunk 2c
(real) and chunk 2c+1 (imaginary).
"""
# ruff: noqa: F401, I001  every name stays importable from here
from __future__ import annotations

from .switches import (_ATTN_PAIR, _SM_JOINT, _LANE_HOIST, _PACK, _BSGS, _SM_HPACK, _SM_KPACK, _KV_SHARE, _PRE_PERIODIC,
                       _WROT, _JOINT_FORCE)
from .chunks import Chunks, split, join, name_inputs, prompt_slots, encode_prompt, decrypt_prompt
from .token_linear import _lane0, unpack, pack, dense_linear, _n_out, _bsgs, _tail, pair_linears, _add_bias
from .diag_linear import DiagLinear, _LazyRows, diag_apply, diag_bias, diag_rot_steps
from .lanes import lane_rotate, lane_rotate_all, rope_lanes, _lane_vec, _upper_heads, prefill_rot_steps
from .scores import (_offsets, _kcs, prefix_offset, public_offset, _bsgs_on, _bsgs_block_offset, _bsgs_block_of,
                     _layout_tag, _score_valid, _hp, _hp_pair, _hp_valid, _kp, _kp_pair, _pair_of, _kp_win, _kp_upper,
                     _kp_shift, _kp_valid, _kp_fits, _kp_sum, _upper_of, _valid_of, _kcs_of, _periodic_valid)
from .public_prefix import PublicPrefix, public_prefix_mats, _vkey
from .softmax import (_DBG, _KcExtrapolated, recip_lanes, _sm_active, shift_keys, centre_keys, _score_mean, _sm_cheb,
                      _sm_tail, _sm_joint, prefill_softmax)
from .attention import prefill_attention
from .lockstep import Pair, LockstepOps, lockstep_rt
from .norm import shift_lanes, norm_pair, _region_mask, norm_all
from .activation import (_SILU_SINGLE, _SILU_SINGLE_TOL, _SILU_SINGLE_EPS, _SILU_SINGLE_DEGS, _SILU_SINGLE_ABS,
                         _SILU_SINGLE_ERR, _GLU_LEAN, _silu_single_cache, act_core, silu_single_coeffs, gelu_pair,
                         gelu_joint)
from .evict import (_EVICT, _EVICT_SITES, _POOL_TRIM, _POOL_TRIM_BELOW_GB, _POOL_TRIM_EVERY, _trim_count,
                    _EVICT_BELOW_GB, _EVICT_UNUSED, _EVICT_ALL_BELOW_GB, evict_block_masks)
from .planned import planned_exit, compile_blocks, PlannedPrefill


from perseus.compat import moved  # noqa: E402  (earlier names; a switch set on the package reaches its modules)

__getattr__ = moved(__name__)
