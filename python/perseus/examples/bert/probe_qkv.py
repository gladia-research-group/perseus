"""Per-layer max |q|, |k|, |v|, |score|, |attention output| of BERT at T=128 (the CCMM operand / shift bounds; diagnostic)."""
import sys

import numpy as np

from perseus.transformer import ref

from . import data as D

SITES = ("q", "k", "v", "scores", "attn")


def main():
    st, cl = D.store(), D.client()
    mx = np.zeros((12, len(SITES)))

    def see(b, name, value):
        if name in SITES:
            i = SITES.index(name)
            mx[b, i] = max(mx[b, i], np.abs(value).max())
    for text in [s for s, _ in D.sentences(32)] + [D.TEXT128.read_text().strip()]:
        ids, n = D.encode(text, 128)
        ref.exact_blocks(st, D.embed(ids, cl), see=see, eps=D.EPS, keys=n, post_norm=True)
    print("layer max|q| max|k| max|v| max|score| max|o|")
    for b in range(12):
        print(b, " ".join(f"{v:7.2f}" for v in mx[b]), flush=True)
    print("all ", " ".join(f"{v:7.2f}" for v in mx.max(0)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
