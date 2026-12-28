"""Decode attention from primitives: the K/V cache pushes, q.K^T, the THOR softmax with its head-wise reductions, P.V,
and the attention layers with their bootstrap hints. One module per concept; every name is importable from here."""
# ruff: noqa: F401
from ..config import REF_SINK
from ..poly import rotsum
from .caches import ComplexKVCache, KVCache, v_fold
from .diagonal import (
                       _KDIAG_B,
                       _KDIAG_FROM,
                       _kdiag_deal,
                       _kdiag_mask_item,
                       _kdiag_mask_items,
                       _kdiag_push,
                       _kdiag_qkt,
                       _kdiag_scale,
                       _kdiag_scope,
                       _rescaled,
                       kdiag,
                       kdiag_at,
)
from .grouped import _GQA_MERGE, _gqa_psel, gqa_dims, mha_gqa
from .head_pack import _hp, _hp_counts, _hp_group_item, _hp_slots
from .layers import attend, mha
from .pair_heads import _pack, _pack_items, _pack_rots, _pair, _pair_item, _pair_v, _unpair_items, _unpair_out
from .push import (
                       QAxis,
                       QPad,
                       _kv_bts_scope,
                       _kv_push,
                       _pack_k_pair,
                       _vpair_item,
                       cache_k_push,
                       cache_kv_push_packed_complex,
                       cache_kv_push_pair,
                       cache_v_push,
                       kv_push,
)
from .pv_product import complex_softmax_v, pv_product_name, softmax_v
from .raises import _block_of, _kv_raise, _num_raise, _num_refresh
from .reciprocal import (
                       _hrs_pack_item,
                       _hrs_seed_item,
                       _recip_rounds,
                       _recip_rounds_ops,
                       _seed_site,
                       first_iters,
                       fold_sm_prescale,
                       head_reduce_sum,
)
from .reference import (
                       _centre_mapped,
                       _centre_mask_item,
                       _map_in_scale,
                       _ref0_score,
                       _ref_broadcast,
                       _ref_check,
                       _ref_covers,
                       _ref_heads,
                       _ref_limit,
                       _ref_push,
                       _ref_push_item,
                       _ref_score_mask,
                       _ref_score_mask_pair,
                       _ref_sel_item,
                       _ref_sink_only,
                       _ref_step_items,
                       _ref_top,
                       sink_only,
                       uncentred_only,
)
from .rope import Rope, _rope_items, rope_mask, rope_step_masks
from .score_layout import _general, _gp_out, _gp_scope, _group_mask_item, _key_lanes, _odd_mask_item, sm_periodic
from .scores import _qkt_share, complex_qkt, qkt, qkt_query
from .shift import _shift_check, _shift_quad, shift_slots
from .softmax import _gs_num_first, _gs_num_refresh, _pv_beside, _softmax_half, _softmax_recip, _thor_exp, softmax_thor
from .softmax_masks import _exp_fold_scales, _fold_mask_items, _shift_mask_items, _softmax_mask_items, sm_fold_affine
from .step_masks import attention_step_masks, complex_attention_step_masks


from perseus.compat import moved  # noqa: E402  (earlier names)

__getattr__ = moved(__name__)
