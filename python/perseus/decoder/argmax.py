"""Llama's encrypted argmax and the embedding of the token it picks: the server's loop needs both (GPT-2's are
head.cutmax_argmax_packed and head.feedback_embed).

The vocabulary (128256) fills two complex LM-head tiles, four real ones of N = 32768. CutMax runs on both at once and
leaves the one-hot in the logits' layout; the lookup multiplies it with the embedding. The guess of a two-token step may
look at the first `vocab` token ids only (BPE ids are roughly ordered by frequency): one real tile, from a head of those
columns (`guess_head`), with its own CutMax schedule.

Schedules: `config` (CUTMAX, sections "cutmax" for the whole vocabulary, "cutmax_<n>" for the first n ids), fitted by
scripts/utils/fit_cutmax_llama.py."""
from __future__ import annotations

import json

import numpy as np

from perseus.impl.head import cutmax_argmax_packed, decode_z
from perseus.impl.config import parse_cutmax
from perseus.impl.layout import decode_linear_output, lane_vec
from perseus.impl.linear import linear, linear_sum
from perseus.impl.poly import im_cleanse

from .weights import rotation_of

CUTMAX = "configs/model/approximation/llama31_8b_cutmax/configs.json"


def config(vocab: int | None = None, path: str = CUTMAX):
    """The CutMax schedule of the whole vocabulary, or of its first `vocab` ids."""
    from perseus._paths import resolve
    with open(resolve(path)) as f:
        return parse_cutmax(json.load(f)["cutmax" if vocab is None else f"cutmax_{vocab}"])


# ── weights (slot cache entries of LlamaWeights) ──

def guess_head(lw, vocab: int, attach=None):
    """The LM head of the first `vocab` ids, real, as one (hid, vocab) linear; two output blocks share a plaintext.
    `attach(linear, entry name)`: the coefficient rows of a streamed one (default lw.attach_coeffs)."""
    d = lw.dims

    def W():
        g = (lw.arch.norm_offset + lw.store.tensor("model.norm.weight").astype(np.float64)) * lw.cfgs.ln_f.descale \
            * lw.arch.logit_scale
        W = lw.store.tensor("model.embed_tokens.weight" if lw.arch.tied else "lm_head.weight")[:vocab]
        W, R = W.T.astype(np.float64) * g[:, None], rotation_of(lw.cfgs, d.dim)
        return _pad(W if R is None else R.T @ W, (d.hid, vocab))
    return _attached(lw, attach, f"guess{vocab}.lm", W, d.hid, vocab, True)


def _attached(lw, attach, name, W, d_in, d_out, outputpack=False):
    return (attach or lw.attach_coeffs)(lw._linear(name, W, d_in, d_out, outputpack=outputpack), name)


def _embedding_rows(lw, lo: int, hi: int):
    """Rows lo .. hi - 1 of what LlamaWeights.embedding returns, (hi - lo, hid); zero past the vocabulary."""
    E = lw.store.tensor("model.embed_tokens.weight")[lo:hi].astype(np.float64) * lw.arch.embed_scale
    R = rotation_of(lw.cfgs, lw.dims.dim)
    return _pad(E if R is None else E @ R, (hi - lo, lw.dims.hid))


def _pad(W, shape):
    if W.shape == shape:
        return W
    out = np.zeros(shape, dtype=W.dtype)
    out[:W.shape[0], :W.shape[1]] = W
    return out


def embed_names(lw):
    """The slot cache entries of the whole vocabulary's `embed_tiles`."""
    N = lw.dims.N
    return [f"embed.c{m}" for m in range((int(lw.store.config["vocab_size"]) + 2 * N - 1) // (2 * N))]


def embed_tiles(lw, vocab: int | None = None, attach=None):
    """The embedding as linears of the one-hot: per complex pair (tiles 2m and 2m + 1) 0.5 W_2m - 0.5 i W_2m+1, whose
    real part on z_2m + i z_2m+1 is half the sum; of the first `vocab` ids (a real one-hot) one linear with two output
    blocks per plaintext. `attach`: guess_head's; streamed, the 8192 plaintexts of the whole vocabulary take 2 GB of
    the device and not 20."""
    N, hid = lw.dims.N, lw.dims.hid
    if vocab is not None:
        return [_attached(lw, attach, f"guess{vocab}.embed", lambda: _embedding_rows(lw, 0, vocab), vocab, hid, True)]
    K = (int(lw.store.config["vocab_size"]) + 2 * N - 1) // (2 * N)
    return [_attached(lw, attach, f"embed.c{m}", lambda m=m: 0.5 * _embedding_rows(lw, 2 * m * N, (2 * m + 1) * N)
                      - 0.5j * _embedding_rows(lw, (2 * m + 1) * N, (2 * m + 2) * N), N, hid) for m in range(K)]


# ── the stages ──

def argmax(rt, tiles, cfg, vocab: int, guess: bool = False):
    """The one-hot of the LM head's tiles, in their layout: complex pairs, or the guess's one real tile of `vocab`."""
    from perseus.impl import bootstrap
    with rt.step("cutmax"), bootstrap.stc_first(True):
        return cutmax_argmax_packed(rt, list(tiles), vocab, cfg, W_tile=vocab if guess else None, fresh=8, gain=16.0)


def lookup(rt, z, tiles):
    """The embedding sum_v z_v E_v on lane 0 of every feature's group (what a fresh token's encoding holds), not
    refreshed: its products (8016 at least for 128256 x 4096) run at the bottom of the chain, on the fewest limbs, with
    the lane mask the last level before that refresh. `z`, `tiles`: the argmax's output and embed_tiles."""
    ops, d = rt.ops, rt.dims
    with rt.step("lookup"):
        z = [ops.level_to(ops.copy(x), ops.headroom(2)) for x in z]
        e = linear(rt, z[0], tiles[0]) if tiles[0].outputpack else im_cleanse(ops, linear_sum(rt, z, tiles))
        return rt.mult_mask(e, ("lookup.lane0",), lambda: lane_vec(np.ones(d.dim), d.N, d.t))


# ── decryption (checks) ──

def onehot(rt, z, vocab: int, guess: bool = False):
    if guess:
        return decode_linear_output(np.real(rt.ops.decrypt_slots_complex(z[0])), rt.dims.N, rt.dims.hid, vocab)
    return decode_z(rt, z, vocab, rt.dims.N)


def decode(fhe, z, dims, vocab: int):
    """`onehot` of a planned run's output ciphertexts (complex pairs)."""
    out = []
    for ct in z:
        v = np.asarray(fhe.decrypt_slots_complex(ct))
        out += [decode_linear_output(x, dims.N, dims.hid, dims.N) for x in (v.real, v.imag)]
    return np.concatenate(out)[:vocab]


def features(rt, e):
    """The looked-up embedding, (dim,)."""
    return np.real(rt.ops.decrypt_slots_complex(e))[::rt.dims.t][:rt.dims.dim]
