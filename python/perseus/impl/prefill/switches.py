"""The prefill attention's switches, read when the package is first imported."""
from __future__ import annotations

import os

from perseus.settings import switch, switch_on

# PF_ATTN_PAIR=1: two offsets per q.K^T / P.V product on the complex axis
_ATTN_PAIR = switch_on("PF_ATTN_PAIR", "1", at_import=True)
# PF_SM_JOINT=1: both chunks of a ciphertext share one refresh point after the softmax exp's Chebyshev
_SM_JOINT = switch_on("PF_SM_JOINT", at_import=True)
# PF_LANE_HOIST=B: hoisted K / V lane rotations, B offsets per call (all at once exhausts the pool at t = 64)
_LANE_HOIST = int(switch("PF_LANE_HOIST", "0", at_import=True) or 0)
# PF_ATTN_PACK=l: paired q.K^T / P.V reductions packed 2^l products per ciphertext over windows of d_head / 2^l blocks
_PACK = int(switch("PF_ATTN_PACK", "0", at_import=True) or 0)
# PF_ATTN_BSGS=1 (with PF_ATTN_PACK): lane offsets b + 2^(l+1) g as baby rotations of K / V and giant ones of Q and of
# the P.V sums, the giant lane shift riding the packed placing / unpacking rotations (_bsgs_block_offset); bidirectional
# prompts rotate every chunk cyclically
_BSGS = switch_on("PF_ATTN_BSGS", at_import=True)
# PF_SM_HPACK=1: a head group whose real heads fill at most half of it runs one softmax per query chunk pair
# (2k, 2k + 1), chunk 2k + 1's scores moved onto the group's empty half of chunk 2k's (one chain instead of two; causal:
# two chunks)
_SM_HPACK = switch_on("PF_SM_HPACK", at_import=True)
# PF_SM_KPACK=1: a causal chunk pair (0, 1) whose scores sit in the first half of every key-offset window (d_head past
# the pair's offsets: Gemma-2's 256 offset blocks for 128 tokens) runs one softmax: chunk 1's scores (exact zeros off
# their valid slots) moved half a window up onto chunk 0's empty blocks, the denominator summed per half window (one
# select mask: a level), chunk 1's probabilities moved back for its P.V
_SM_KPACK = switch_on("PF_SM_KPACK", at_import=True)
# PF_KV_SHARE=1: GQA query sets walk each K / V pair together (one complex K / V combination per pair, not per set)
_KV_SHARE = switch_on("PF_KV_SHARE", at_import=True)
# PF_PRE_PERIODIC=1: a prefix score alone in its score ciphertext stays tH-periodic (sparse refreshes, no block select);
# the prefix key / value plaintexts are encoded once per level
_PRE_PERIODIC = switch_on("PF_PRE_PERIODIC", at_import=True)
# PF_ATTN_WROT=bits (with PF_ATTN_BSGS): the packed reductions' window ladders (a sum over the nw windows per product)
# traded for one rotation per window. A window mask after the sum over the windows is the shifted mask before it
# (M_a rot_w(y) = rot_w(M_(a+w) y)). 1: q.K^T with the masks on the K side, K~_w = sum_a M_(a+w) kc_a built once per
# query and key chunk, each giant step's products q K~_w summed over w rotated by w windows. 2: P.V with y rotated by
# w windows once (one hoisted call) and each pair's broadcast pb_a = sum_w M'_(a-w) rot_w(y) (masks on the
# probabilities' side, at their depth). 4: P.V with the masks on the V side instead (V~_w = sum_a M'_(a-w) vc_a,
# one level deeper on V's side). 8 (with 2): each window's complex V pair vc_a built once per query and key chunk and
# shared by the giant steps (one var, so its product preludes can be issued once: PC_MULT_SUM_HOIST). 16 (with 1):
# q.K^T's window rotations on the operands, rot_w(q K~_w) = rot_w(q) rot_w(K~_w): K~_w rotated once per key chunk and
# q once per giant step, so a giant step's nw products are one sum of products (one relinearization under MULT_SUM)
_WROT = int(switch("PF_ATTN_WROT", "0", at_import=True) or 0)
# PF_JOINT_FORCE=1: the joint GELU / softmax refresh is a deliberate bootstrap instead of a hint. PF_PREFILL_JOINT_FORCE
# (when set) is this module's own: a host model whose PF_JOINT_FORCE means its own joint forms (SANA's nl.py: off)
# runs the general prefill (its text encoder) with it on
_JOINT_FORCE = switch_on("PF_PREFILL_JOINT_FORCE", os.environ.get("PF_JOINT_FORCE", "0"), at_import=True)
