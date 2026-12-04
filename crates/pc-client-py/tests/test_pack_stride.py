"""Pack keys in perseus_client: without `sub` a pack key takes the chain's largest safe stride
(`Client.pack_max_stride`), 8 on n32 (its 308-bit pack key modulus over an error 2^181 wider reads as 127 bits) and on
n32/lp4b3/lp2b1; twice that is refused, and the key's relation holds in units of its error's width. Needs
perseus_client only (`maturin build -m crates/pc-client-py/Cargo.toml`):
    python -m pytest crates/pc-client-py/tests/test_pack_stride.py"""
import os
import tempfile

import pytest

cl = pytest.importorskip("perseus_client")

N = 65536


# rows: the bottom level's two primes, then P' (all 9 special primes on n32, 2 on n32/lp4b3/lp2b1)
@pytest.mark.parametrize(("chain", "stride", "rows"), [("n32", 8, 11), ("n32/lp4b3/lp2b1", 8, 4)])
def test_default_pack_stride(chain, stride, rows):
    c = cl.Client(cl.ClientSecret.generate(chain=chain, seed=5, pack=True), chain=chain, seed=6)
    assert c.pack_max_stride() == stride
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "p.pckb")
        c.pack_keygen(path)                                               # no `sub`: the chain's largest safe stride
        assert cl.bundle_info(path)["bytes_by_kind"] == {"pack_ksk": 4 * stride * rows * N}   # [stride][row][N] words
        assert 2 <= c.pack_key_error(path) < 64                         # as wide as its shift: a narrow key would read 1
        with pytest.raises(Exception, match=f"stride {2 * stride} leaves degree"):
            c.pack_keygen(os.path.join(tmp, "refused.pckb"), sub=2 * stride)
