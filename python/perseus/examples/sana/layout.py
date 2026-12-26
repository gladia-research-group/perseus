"""SANA's latent image on ciphertexts: IMG x IMG tokens (24 at 768 px) of D channels on a perseus.dit.layout.TokenGrid.
SANA_TIGHT_ROWS (read here, at import: set it before any sana import; a plan is cut for one of the two) packs the image's
rows without a gap: 5 chunk pairs instead of 6 at 768 px."""
from __future__ import annotations

from perseus.settings import switch_on
from perseus.dit.layout import LANES, N, NCH, TokenGrid, decode, encode  # noqa: F401
from .hf import RES

D = 1152
IMAGE = TokenGrid(RES // 32, switch_on("SANA_TIGHT_ROWS", at_import=True))     # DC-AE's 32 x
IMG, GRID, G, TOK = IMAGE.img, IMAGE.row, IMAGE.G, IMAGE.slots                # GRID: token slots per image row
to_slots, tokens, from_slots = IMAGE.to_slots, IMAGE.tokens, IMAGE.from_slots


def geometry():
    """(Dims, Blocks, Chunks) of the residual stream for perseus.impl.blocked (norm_blocked, shift_blocked):
    hid 1536 = 3 blocks over the 1152 channels. The head fields only satisfy Blocks' check (the SANA attention
    kernels are this package's)."""
    from perseus.impl.blocked import Blocks
    from perseus.impl.layout import Dims
    from perseus.impl.prefill import Chunks
    d = Dims(N, 3 * NCH, D, 24, 18, 12 * NCH, 5760)
    B = Blocks(d, NCH)
    return d, B, Chunks(TOK, B.t, bidir=True)


from perseus.compat import moved  # noqa: E402  (earlier names)

__getattr__ = moved(__name__)
