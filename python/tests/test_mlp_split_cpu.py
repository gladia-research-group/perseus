"""LLAMA_MLP_SPLIT (decoder/weights.mlp_parts): the MLP's real width as power-of-two slices instead of one width
padded to E, each slice its own gate / up / down. The slices of a padded MLP (Gemma-2-2B's 9216 of 16384 = 8192 +
1024), none where they would not save width (Llama-3-8B's 14336 in two slices pads back to 16384); and on the numpy fake
a hidden -> slice -> hidden MLP whose narrow slice reads the hidden through interleave_rows and writes it through
interleave_cols equals the dense product exactly, its activation masks (mlp_mask) on the slices' real slots."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from perseus.decoder import weights as W  # noqa: E402
from perseus.impl import fake, layout  # noqa: E402
from perseus.impl.layout import decode_linear_output, linear_rot_steps  # noqa: E402
from perseus.impl.linear import EncodedLinear, linear  # noqa: E402
from perseus.impl.ops import FheOps  # noqa: E402
from perseus.impl.rt import Rt  # noqa: E402


@pytest.mark.parametrize("n, E, E_real, want", [
    ("2", 16384, 9216, [(0, 8192, 8192), (8192, 1024, 1024)]),     # Gemma-2-2B
    ("2", 16384, 14336, []),                                        # Llama-3-8B: two slices pad back to E
    ("3", 16384, 14336, [(0, 8192, 8192), (8192, 4096, 4096), (12288, 2048, 2048)]),
    ("2", 4096, 3072, [(0, 2048, 2048), (2048, 1024, 1024)]),       # GPT-2
    ("0", 16384, 9216, []),
    ("2", 16384, 9000, [(0, 8192, 8192), (8192, 1024, 808)]),       # the last slice padded
])
def test_mlp_parts(monkeypatch, n, E, E_real, want):
    monkeypatch.setenv("LLAMA_MLP_SPLIT", n)
    d = layout.Dims(32768, 4096, 2304, 16, 8, E, E_real)
    assert W.mlp_parts(d) == want


def test_split_mlp_matches_dense():
    """hid 512 (t = 8), E_real 1152 = 1024 + 128: Gemma-2-2B's shapes at N / 8."""
    N, hid, parts = 4096, 512, [(0, 1024), (1024, 128)]
    steps = set()
    for _o, w in parts:
        steps |= linear_rot_steps(N, hid, w) | linear_rot_steps(N, w, hid)
    fhe, inf = fake.make_fake(complex_payload=True, N=N, hid=hid, dim=320, H=8, H_real=4, E=2048, E_real=1152,
                              rot_steps=steps)
    rt = Rt(FheOps(inf, fake.core, fhe.unit), layout.Dims.from_inf(inf))
    ops, d = rt.ops, rt.dims
    rng = np.random.default_rng(3)
    x = rng.standard_normal(d.dim)
    G = rng.standard_normal((hid, 1152)) * (np.arange(hid) < d.dim)[:, None]
    D = rng.standard_normal((1152, hid))
    want = (x @ G[:d.dim]) @ D
    xc = ops.encode_token(x)
    out = None
    for off, w in parts:
        narrow = w < hid
        g = W.interleave_rows(G[:, off:off + w], w) if narrow else G[:, off:off + w]
        dn = W.interleave_cols(D[off:off + w], w) if narrow else D[off:off + w]
        y = linear(rt, xc, EncodedLinear.encode(g, N, hid, w))
        y = ops.mult_pt(y, W.mlp_mask(d, w, w, 1.0))     # the activation's lane mask, at scale 1
        z = linear(rt, y, EncodedLinear.encode(dn, N, w, hid))
        out = z if out is None else ops.add(out, z)
    got = decode_linear_output(ops.decrypt_slots(out), N, hid, hid)
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-10 * np.abs(want).max())


def test_merged_glu_matches_the_slices(monkeypatch):
    """LLAMA_MLP_MERGE: one activation over both slices gives the same MLP as one per slice, padding included."""
    from types import SimpleNamespace

    from perseus.examples.llama.block import _merged_glu
    monkeypatch.setenv("LLAMA_MLP_SPLIT", "2")
    monkeypatch.setenv("LLAMA_MLP_MERGE", "1")
    N, hid, E_real = 4096, 512, 1100
    steps = {-1, 1}
    for w in (1024, 128):
        steps |= linear_rot_steps(N, hid, w) | linear_rot_steps(N, w, hid)
    fhe, inf = fake.make_fake(complex_payload=True, N=N, hid=hid, dim=320, H=8, H_real=4, E=2048, E_real=E_real, rot_steps=steps)
    rt = Rt(FheOps(inf, fake.core, fhe.unit), layout.Dims.from_inf(inf))
    ops, d = rt.ops, rt.dims
    parts = W.mlp_parts(d)
    assert len(parts) == 2 and W.mlp_merged(d)
    rng = np.random.default_rng(3)
    x = rng.standard_normal(d.dim)
    G, U = (rng.standard_normal((hid, 2048)) * (np.arange(hid) < d.dim)[:, None] * (np.arange(2048) < E_real) for _ in range(2))
    D = rng.standard_normal((2048, hid))
    sq = lambda v: 0.5 + v - 0.25 * v * v                           # any polynomial with f(0) != 0
    want = (sq(x @ G[:d.dim]) * (x @ U[:d.dim]))[:E_real] @ D[:E_real]
    monkeypatch.setattr("perseus.examples.llama.block.activation",
                        lambda rt, g, _c: ops.add(ops.sub(g, ops.mult(ops.square(g), 0.25)), 0.5))
    xc = ops.encode_token(x)
    rows = lambda M, o, w: W.interleave_rows(M[:, o:o + w], w) if w < hid else M[:, o:o + w]
    gu = [[linear(rt, xc, EncodedLinear.encode(rows(M, o, w), N, hid, w)) for M in (G, U)] for o, w, _r in parts]
    _a, hs = _merged_glu(rt, gu, [SimpleNamespace(width=w, real=r, tag=f"s{o}x{w}") for o, w, r in parts], ("silu", None))
    out = None
    for h, (o, w, _r) in zip(hs, parts):
        dn = W.interleave_cols(D[o:o + w], w) if w < hid else D[o:o + w]
        z = linear(rt, h, EncodedLinear.encode(dn, N, w, hid))
        out = z if out is None else ops.add(out, z)
    got = decode_linear_output(ops.decrypt_slots(out), N, hid, hid)
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-10 * np.abs(want).max())
