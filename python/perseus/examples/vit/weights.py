"""HF ViT weights under the GPT-2 export's tensor names (perseus/transformer/weights.py reads them), the
image -> encrypted-input rows, the per-token embedding offsets and the float64 reference."""
from __future__ import annotations

import numpy as np

from perseus.settings import switch
from perseus.transformer import ref
from perseus.transformer.store import MappedStore

MODEL = switch("VIT_MODEL", "google/vit-base-patch16-224", at_import=True)
# VIT_MASSIVE="187,382,759,183": the residual stream carries these channels (ViT-B/16's massive activations, up to
# ~1.7e3 from block 5 on) times VIT_MASSIVE_SCALE, so every ciphertext's range (the refreshes' precision) stays ~1e2;
# the producing linears carry the scale, each LayerNorm restores it at its input, the client on the decrypted rows
MASSIVE = [int(c) for c in switch("VIT_MASSIVE", "", at_import=True).split(",") if c]
MASSIVE_SCALE = float(switch("VIT_MASSIVE_SCALE", "0.03125", at_import=True))


def residual_scale(dim=768):
    r = np.ones(dim)
    r[MASSIVE] = MASSIVE_SCALE
    return r


T, P, D = 197, 16, 768


def snapshot():
    from huggingface_hub import snapshot_download
    return snapshot_download(MODEL, allow_patterns=["*.json", "*.safetensors"])


class VitStore(MappedStore):
    def __init__(self, path=None):
        super().__init__(path or snapshot())

    def _map(self, name):
        p = name.split(".")
        if name == "transformer.wte.weight":
            return self.r("classifier.weight")
        if name == "transformer.wpe.weight":
            return self.r("vit.embeddings.position_embeddings")[0]
        if name.startswith("transformer.ln_f."):
            return self.r("vit.layernorm." + p[-1])
        b, rest = int(p[2]), ".".join(p[3:])
        L = f"vit.encoder.layer.{b}."
        a = L + "attention.attention."
        if rest.startswith("ln_1."):
            return self.r(L + "layernorm_before." + p[-1])
        if rest.startswith("ln_2."):
            return self.r(L + "layernorm_after." + p[-1])
        if rest.startswith("attn.c_attn."):
            return np.concatenate([self.r(a + f"{x}.{p[-1]}") for x in ("query", "key", "value")], axis=0)
        if rest.startswith("attn.c_proj."):
            return self.r(L + "attention.output.dense." + p[-1])
        if rest.startswith("mlp.c_fc."):
            return self.r(L + "intermediate.dense." + p[-1])
        if rest.startswith("mlp.c_proj."):
            return self.r(L + "output.dense." + p[-1])
        raise KeyError(name)


def pixels(path):
    """ViTImageProcessor: RGB, bilinear 224 x 224, (x / 255 - 0.5) / 0.5."""
    from PIL import Image
    im = Image.open(path).convert("RGB").resize((224, 224), Image.BILINEAR)
    return (np.asarray(im, dtype=np.float64) / 255.0 - 0.5) / 0.5          # (224, 224, 3)


def patch_rows(px):
    """(T, 768): row 0 (CLS) zero, row 1 + 14 i + j the patch (i, j) flattened (channel, y, x) as the conv weight."""
    g = px.reshape(14, P, 14, P, 3).transpose(0, 2, 4, 1, 3).reshape(196, 3 * P * P)
    return np.vstack([np.zeros((1, 3 * P * P)), g])


def patch_matrix(store):
    """The conv as (768 in, 768 out)."""
    return store.r("vit.embeddings.patch_embeddings.projection.weight").reshape(D, -1).T


def embed_offsets(store):
    """(T, 768) added after the patch PCMM: CLS + pos 0 on row 0, conv bias + pos t on the patch rows."""
    pos = store.r("vit.embeddings.position_embeddings")[0]
    off = pos.copy()
    off[0] += store.r("vit.embeddings.cls_token")[0, 0]
    off[1:] += store.r("vit.embeddings.patch_embeddings.projection.bias")
    return off


def embed(store, rows):
    return rows @ patch_matrix(store) + embed_offsets(store)


def _ref_args(store):
    """The float64 reference's settings (ref.block); VIT_REF_CAUSAL: the causal variant (diagnostic)."""
    return {"heads": int(store.config.get("num_attention_heads", 12)), "eps": _eps(store),
            "causal": bool(switch("VIT_REF_CAUSAL"))}


def _eps(store):
    return float(store.config.get("layer_norm_eps", 1e-12))


def exact_blocks(store, x, n_layers=12):
    """The blocks in float64 on the embedded rows: the per-block hidden states."""
    return ref.exact_blocks(store, x, n_layers, **_ref_args(store))


def logits(store, hidden):
    """Final LayerNorm + the classifier on the CLS row of decrypted hidden rows."""
    h = np.asarray(hidden, dtype=np.float64)[:1]
    n = ref.layer_norm(h, store.tensor("transformer.ln_f.weight"), store.tensor("transformer.ln_f.bias"), _eps(store))
    return n @ store.r("classifier.weight").T + store.r("classifier.bias")


def block_taps(store, x, b=0):
    """Block b's float64 values at Encoder.tap's points (x: the block's input rows), and the GELU input's range."""
    v = ref.block_values(store, b, x, **_ref_args(store))
    return {"ln1": ref.layer_norm(v["ln1_in"], 1.0, 0.0, _eps(store)), "attn_out": v["attn_out"],
            "ln2": ref.layer_norm(v["ln2_in"], 1.0, 0.0, _eps(store)), "mlp_out": v["mlp_out"],
            "u_max": np.abs(v["gelu_in"]).max()}


from perseus.compat import moved  # noqa: E402  (earlier names)

__getattr__ = moved(__name__)
