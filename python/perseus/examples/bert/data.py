"""BERT-base SST-2: the exported weights, the client ends (embeddings + LayerNorm, pooler + tanh + classifier), the
inputs (SST-2 sentences padded to T) and the float64 reference encoder."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from perseus.settings import switch
from perseus.transformer import ref
from perseus.transformer.ref import gelu_erf as gelu  # noqa: F401  (an earlier name)
from perseus.transformer.weights import RawStore

MODEL = "textattack/bert-base-uncased-SST-2"
TEXT128 = Path(__file__).with_name("bert128_text.txt")
EPS = 1e-12                     # the LayerNorms'
STATS = {"ln1_in": "ln1", "ln2_in": "ln2", "gelu_in": "gelu", "scores": "scores"}     # ref.block's name -> the site's


def export_dir():
    hf = switch("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    return Path(hf) / "perseus" / "models" / MODEL / "classic"


def store():
    """The perseus export (weights.bin.zip, transformer.h.<b>.* grammar: perseus/export.py _bert_tensors)."""
    return RawStore(str(export_dir() / "weights.bin.zip"))


def client():
    return dict(np.load(export_dir() / "client.npz"))


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL)


def sentences(n: int, split: str = "validation"):
    """The first n SST-2 sentences of `split` with their labels."""
    from datasets import load_dataset
    ds = load_dataset("nyu-mll/glue", "sst2", split=split)
    return [(r["sentence"], int(r["label"])) for r in ds.select(range(min(n, len(ds))))]


def encode(text: str, T: int):
    """Token ids padded with [PAD] to T, and the real length (truncated to T)."""
    tok = tokenizer()
    ids = tok(text, truncation=True, max_length=T)["input_ids"]
    n = len(ids)
    return np.asarray(ids + [tok.pad_token_id] * (T - n), dtype=np.int64), n


def text128():
    ids, n = encode(TEXT128.read_text().strip(), 128)
    if n != 128:
        raise ValueError(f"{TEXT128} tokenizes to {n} tokens, not 128")
    return ids, n


def drawn(count: int, seed: int, T: int):
    """`count` texts of random SST-2 validation sentences, each filling all T tokens: [(ids, T)]."""
    sents = [s for s, _lab in sentences(10 ** 9)]
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < count:
        ids, n = encode(" ".join(sents[i] for i in rng.integers(len(sents), size=T)), T)
        assert n == T
        out.append((ids, n))
    return out


def embed(ids, cl=None):
    """Client front: word + position + token-type (0) embeddings, then the embeddings LayerNorm: (T, 768)."""
    cl = client() if cl is None else cl
    T = len(ids)
    x = cl["word_embeddings"][ids] + cl["position_embeddings"][:T] + cl["token_type_embeddings"][0]
    return ref.layer_norm(x.astype(np.float64), cl["emb_ln_weight"], cl["emb_ln_bias"], EPS)


def head(hidden_cls, cl=None):
    """Client back: pooler dense + tanh + classifier on the CLS row: the 2 logits."""
    cl = client() if cl is None else cl
    p = np.tanh(cl["pooler_weight"] @ hidden_cls + cl["pooler_bias"])
    return cl["classifier_weight"] @ p + cl["classifier_bias"]


def exact_blocks(st, rows, n_keys, n_layers=12, stats=None):
    """The post-LN blocks in float64 on the embedded rows (T, 768), keys >= n_keys masked: per-block hidden states.
    `stats` (dict) collects per-site arrays: ln1 / ln2 inputs, the GELU input, the attention scores."""
    def see(b, name, value):
        if name in STATS:
            stats.setdefault((STATS[name], b), []).append(value)
    return ref.exact_blocks(st, rows, n_layers, see=None if stats is None else see, eps=EPS, keys=n_keys,
                            post_norm=True)


def kl2(logits, ref):
    """KL(ref || logits) of the 2-class softmaxes."""
    def lsm(z):
        z = np.asarray(z, dtype=np.float64)
        m = z.max()
        return z - m - np.log(np.exp(z - m).sum())
    a, b = lsm(ref), lsm(logits)
    return float(np.sum(np.exp(a) * (a - b)))


from perseus.compat import moved  # noqa: E402  (earlier names)

__getattr__ = moved(__name__)
