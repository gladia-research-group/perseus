"""ResNet-18 on ImageNet (torchvision IMAGENET1K_V1, 69.76 % top-1): the checkpoint, its convs with BatchNorm folded in,
the float64 torch reference (with hooks for the ReLU / max-pool approximations) and the validation images.

The images: the 3,000-image ImageNet-1k validation subset hunarbatra/imagenet1k_val_3k (3 per class, sorted by
class). The test set is the first image of every class (indices 3 c), `--n` of them spread over the classes
(`test_indices`); the calibration reads the other two of each class, so no test image is seen by the calibration.
Preprocessing is torchvision's eval transform: resize the shorter side to 256 (bilinear), center crop 224, normalize."""
from __future__ import annotations

import hashlib
import io
import os
import urllib.request

import numpy as np

from perseus.settings import switch

URL = "https://download.pytorch.org/models/resnet18-f37072fd.pth"
VAL_URL = "https://huggingface.co/datasets/hunarbatra/imagenet1k_val_3k/resolve/main/data/validation-00000-of-00001.parquet"
MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])
WIDTHS = (64, 128, 256, 512)
DEPTH = 2                  # blocks per stage


def _fetch(url, path):
    if not os.path.exists(path):
        tmp = path + ".part"
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, path)
    return path


def checkpoint():
    from perseus.hub import cache_dir
    path = _fetch(URL, os.path.join(cache_dir("resnet18"), os.path.basename(URL)))
    with open(path, "rb") as f:     # torchvision names the file after its sha256 prefix
        assert hashlib.sha256(f.read()).hexdigest().startswith(URL.rsplit("-", 1)[1][:8]), path
    return path


def state_dict(path=None):
    import torch
    sd = torch.load(path or switch("RESNET18_WEIGHTS") or checkpoint(), map_location="cpu", weights_only=True)
    return {k: v.detach().double().numpy() for k, v in sd.items() if not k.endswith("num_batches_tracked")}


def _folded(sd, conv, bn):
    from perseus.impl.conv import fold_bn
    return fold_bn(sd[conv + ".weight"], None, sd[bn + ".weight"], sd[bn + ".bias"],
                   sd[bn + ".running_mean"], sd[bn + ".running_var"])


def blocks(sd):
    """(stem, [(name, stride, conv1, conv2, shortcut | None)], fc): every conv as (W, b) with its BN folded."""
    stem = _folded(sd, "conv1", "bn1")
    out = []
    for s in range(len(WIDTHS)):
        for i in range(DEPTH):
            p = f"layer{s + 1}.{i}"
            short = _folded(sd, p + ".downsample.0", p + ".downsample.1") if p + ".downsample.0.weight" in sd else None
            out.append((p, 2 if s and not i else 1, _folded(sd, p + ".conv1", p + ".bn1"),
                        _folded(sd, p + ".conv2", p + ".bn2"), short))
    return stem, out, (sd["fc.weight"], sd["fc.bias"])


def dead_stem(stem, xmax=2.7):
    """The stem's output channels whose BN-folded conv is negative on every input with |x| <= xmax (the normalized
    images reach 2.64): ReLU(conv) = 0 there, so leaving them out of the stem and the pool is exact (torchvision's
    ResNet-18: 2, 4, 7, 9, 13, 36, 38, 48, weights below 2e-8, biases negative)."""
    W, b = np.asarray(stem[0], dtype=np.float64), np.asarray(stem[1], dtype=np.float64)
    return [int(c) for c in np.nonzero(np.abs(W).reshape(len(W), -1).sum(1) * xmax + b < 0)[0]]


def maxpool_parts(y):
    """The 3 x 3 / stride 2 / pad 1 max pool of y (n, C, 2H, 2W) as its three-way maxes over the stride-2 phases:
    [(a, b, c)] whose max(max(a, b), c) is the pool, in the order the encrypted model takes them (rows of each phase,
    then the columns); zero padding (the ReLU follows, so max(window, 0) is unchanged)."""
    import torch
    import torch.nn.functional as F
    P = {(a, b): y[:, :, a::2, b::2] for a in (0, 1) for b in (0, 1)}

    def shc(t):     # t(h, w - 1)
        return F.pad(t, (1, 0, 0, 0))[:, :, :, :-1]

    def shr(t):     # t(h - 1, w)
        return F.pad(t, (0, 0, 1, 0))[:, :, :-1, :]
    return P, shc, shr


def reference(sd, x, relu=None, mx=None, collect=None, dead=()):
    """float64 forward of normalized images x (n, 3, 224, 224) on the folded convs -> (n, 1000) logits. `relu(t, site)`
    replaces the activation (default: the exact max(t, 0)), `mx(a, b, site)` the pairwise max of the pool (default:
    exact); sites "stem", "mp.<k>", "<block>.a1", "<block>.a2". `collect(site, t)` sees every activation input. `dead`:
    stem channels left out (dead_stem: 0 after the stem ReLU, as the encrypted model has them)."""
    import torch
    import torch.nn.functional as F
    act = relu or (lambda t, site: torch.clamp_min(t, 0))
    mxf = mx or (lambda a, b, site: torch.maximum(a, b))
    stem, blks, (fw, fb) = blocks(sd)
    T = torch.from_numpy

    def A(t, site):
        if collect:
            collect(site, t)
        return act(t, site)

    def M(a, b, site):
        if collect:
            collect(site, a - b)
        return mxf(a, b, site)

    def conv(t, Wb, stride):
        return F.conv2d(t, T(Wb[0]), T(Wb[1]), stride=stride, padding=Wb[0].shape[-1] // 2)

    with torch.no_grad():
        y = conv(T(np.asarray(x, dtype=np.float64)), stem, 2)
        if collect:
            collect("stem.y", y)
        P, shc, shr = maxpool_parts(y)
        c0 = M(M(P[0, 0], P[0, 1], "mp.0"), shc(P[0, 1]), "mp.1")
        c1 = M(M(P[1, 0], P[1, 1], "mp.2"), shc(P[1, 1]), "mp.3")
        m = M(M(c0, c1, "mp.4"), shr(c1), "mp.5")
        h = A(m, "stem")
        if len(dead):
            h[:, list(dead)] = 0.0
        for p, stride, c1_, c2, short in blks:
            t = conv(A(conv(h, c1_, stride), p + ".a1"), c2, 1)
            h = A(t + (conv(h, short, stride) if short is not None else h), p + ".a2")
        return (h.mean(dim=(2, 3)) @ T(fw).T + T(fb)).numpy()


def preprocess(img):
    """PIL image -> normalized (3, 224, 224): resize shorter side 256 (bilinear), center crop 224."""
    from PIL import Image
    img = img.convert("RGB")
    w, h = img.size
    s = 256 / min(w, h)
    img = img.resize((max(256, round(w * s)), max(256, round(h * s))), Image.BILINEAR)
    w, h = img.size
    l, t = (w - 224) // 2, (h - 224) // 2
    a = np.asarray(img.crop((l, t, l + 224, t + 224)), dtype=np.float64) / 255.0
    return ((a - MEAN) / STD).transpose(2, 0, 1)


def _val_path():
    p = switch("IMAGENET_VAL3K")
    if p:
        return p
    from perseus.hub import cache_dir
    return _fetch(VAL_URL, os.path.join(cache_dir("imagenet1k_val_3k"), "validation-00000-of-00001.parquet"))


def test_indices(n, start=0):
    """`n` test images: the first image of every (1000 / n)-th class, from the `start`-th."""
    step = max(1, 1000 // max(n, 1))
    cls = [(start + i) * step % 1000 for i in range(n)]
    return [3 * c for c in cls]


def calib_indices(n):
    """The calibration images: the second and third image of each class (never a test image)."""
    idx = [3 * c + k for k in (1, 2) for c in range(1000)]
    return idx[:n]


def _decode(blobs):
    from PIL import Image
    return np.stack([preprocess(Image.open(io.BytesIO(b))) for b in blobs]).astype(np.float32)


def parquet_images(path, n, start=0, seed=0, chunk=500, workers=8):
    """Chunks of (<= chunk, 3, 224, 224) normalized float32 images: rows perm[start:start + n] of an image parquet (an
    "image" column of encoded images, e.g. ImageNet training images resized to 256), perm =
    numpy.random.default_rng(seed).permutation(rows); the test preprocessing (`preprocess`), decoded by `workers`
    processes."""
    from concurrent.futures import ProcessPoolExecutor

    import pyarrow.parquet as pq
    t = pq.read_table(path, columns=["image"])
    rows = np.random.default_rng(seed).permutation(t.num_rows)[start:start + n]
    if len(rows) < n:
        raise ValueError(f"{path}: {t.num_rows} rows, asked for rows {start}..{start + n}")
    col = t.column("image")
    with ProcessPoolExecutor(workers) as pool:
        for i in range(0, n, chunk):
            blobs = [col[int(r)].as_py()["bytes"] for r in rows[i:i + chunk]]
            per = -(-len(blobs) // workers)
            yield np.concatenate(list(pool.map(_decode, [blobs[j:j + per] for j in range(0, len(blobs), per)])))


def images(indices):
    """(n, 3, 224, 224) normalized images and their labels."""
    import pyarrow.parquet as pq
    from PIL import Image
    t = pq.read_table(_val_path(), columns=["image", "label"])
    imgs, labs = t.column("image"), t.column("label")
    xs, ys = [], []
    for i in indices:
        xs.append(preprocess(Image.open(io.BytesIO(imgs[i].as_py()["bytes"]))))
        ys.append(int(labs[i].as_py()))
    return np.stack(xs), np.array(ys)
