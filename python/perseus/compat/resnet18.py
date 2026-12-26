"""The earlier names of examples/resnet18 (ResNet-18 / ImageNet) on perseus.convnet: resnet.py's for the ImageNet
network, and the calibration's float network with its activations."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from perseus.convnet import fit, models, ranges
from perseus.convnet import weights as W
from perseus.convnet.activation import _channels, chebyshev
from perseus.convnet.layouts.paired import Paired, stem_on_depth, to_depth
from perseus.convnet.network import Network
from perseus.convnet.weights import exact as exact_relu
from perseus.convnet.weights import exact_max as exact_mx

from .resnet import Block, Hook, Staged, arch, at, folded, forward64, network, relu_exact, series
from .resnet import relu_act as ladder_act

WIDTHS = (64, 128, 256, 512)
DEPTH = 2                  # blocks per stage
GRID = 64
MP = tuple(f"mp.{i}" for i in range(6))
GROUPS = [list(MP) + ["stem", "layer1.0.a2", "layer1.1.a2"]] + [[f"layer{k}.0.a2", f"layer{k}.1.a2"] for k in (2, 3, 4)]
NB = fit.BINS


# ── weights.py ──
def blocks(sd):
    """(stem, [(name, stride, conv1, conv2, shortcut | None)], fc): every conv as (W, b) with its BN folded."""
    return folded(sd, len(WIDTHS), DEPTH)


def dead_stem(stem, xmax=2.7):
    """convnet.weights.dead_stem of the stem's (W, b)."""
    return W.dead_stem(SimpleNamespace(stem=[np.asarray(v, dtype=np.float64) for v in stem]), xmax)


def maxpool_parts(y):
    """The stride-2 phases {(a, b): y[2 h + a, 2 w + b]} of y (n, C, 2H, 2W), and a phase moved by one pixel to the
    right and down, zeros coming in (convnet.weights.max_pool)."""
    import torch.nn.functional as F
    P = {(a, b): y[:, :, a::2, b::2] for a in (0, 1) for b in (0, 1)}
    return P, lambda t: F.pad(t, (1, 0, 0, 0))[:, :, :, :-1], lambda t: F.pad(t, (0, 0, 1, 0))[:, :, :-1, :]


def reference(sd, x, relu=None, mx=None, collect=None, dead=()):
    """float64 forward of normalized images x (n, 3, 224, 224) on the folded convs -> (n, 1000) logits. `relu(t, site)`
    replaces the activation, `mx(a, b, site)` the pairwise max of the pool (default: exact); `collect(site, t)` sees
    every activation input, the pool's differences and the stem conv's output "stem.y"; `dead`: stem channels at 0 after
    the stem ReLU."""
    net, relu, mx = network(*blocks(sd), size=224, pool=True), relu or exact_relu, mx or exact_mx
    if collect is None:
        return forward64(net, x, relu, mx, dead)
    import torch

    def see(t, site):
        collect(site, t)
        return relu(t, site)

    def see_mx(a, b, site):
        collect(site, a - b)
        return mx(a, b, site)
    y = conv(torch.from_numpy(np.asarray(x, dtype=np.float64)), [torch.from_numpy(v) for v in net.stem], 2)
    collect("stem.y", y)
    return forward64(net, x, see, see_mx, dead)


def site_max(sd, x, batch=50):
    from perseus.examples.resnet18.calibrate import site_max as new
    return new(network(*blocks(sd), size=224, pool=True), x, batch)


# ── lowdepth.py: the float network and its activations ──
class Net:
    """Folded weights as tensors."""

    def __init__(self, stem, blks, fc, dev="cpu", dtype=None):
        import torch
        self.dev, self.dtype = dev, dtype or torch.float64
        t = lambda v: torch.as_tensor(np.asarray(v), dtype=self.dtype, device=dev)
        f = lambda w: None if w is None else tuple(map(t, w))
        self.stem, self.fc = f(stem), f(fc)
        self.blks = [Block(p, s, f(a), f(b), f(c)) for p, s, a, b, c in blks]

    blocks = property(lambda self: [Block(*b) for b in self.blks])
    arch = property(lambda self: arch(self.stem, self.blks, self.fc, 224, True))

    def numpy(self):
        """(stem, blks, fc) of float64 arrays (`blocks`' form)."""
        g = lambda w: None if w is None else tuple(v.double().cpu().numpy() for v in w)
        return g(self.stem), [Block(p, s, g(a), g(b), g(c)) for p, s, a, b, c in self.blks], g(self.fc)


class Act:
    """relu(t, site) = B r_site(t / B) and mx(a, b, site) = b + d step(d / B_mp) + shift_site (d = a - b), from the
    configs.json "lp" section. `mp_B`: per-comparison scales instead of its one. `over`: the largest |input / B|."""

    def __init__(self, spec, mp_B=None):
        s = series(spec)
        self.B, self.c, self.rs = s.scales, s.coefs, s.shift
        self.stages, self.site_stages, self.shift = s.pool_stages, s.pool_own, s.pool_shift
        self.mp_B, self.Bm, self.over = mp_B, np.asarray(spec["mp"]["B"], dtype=np.float64), 0.0

    def _unit(self, t, B):
        u = t / _channels(B, t)
        self.over = max(self.over, float(u.abs().max()))
        return u

    def __call__(self, t, site):
        out = _channels(self.B[site], t) * chebyshev(self._unit(t, self.B[site]), self.c[site])
        return out + _channels(self.rs[site], t) if site in self.rs else out

    def step(self, d, site):
        y = self._unit(d, self.Bm if self.mp_B is None else self.mp_B[site])
        for c, h in self.site_stages.get(site, self.stages):
            y = chebyshev(y / h, c)
        return y

    def mx(self, a, b, site):
        d = a - b
        out = b + d * self.step(d, site)
        return out + _channels(self.shift[site], d) if site in self.shift else out


def conv(t, Wb, stride):
    import torch.nn.functional as F
    return F.conv2d(t, Wb[0], Wb[1], stride=stride, padding=Wb[0].shape[-1] // 2)


def pool(y, mx):
    P, right, down = maxpool_parts(y)
    return W.max_pool(P, lambda t, d: down(t) if d else right(t), mx)


def forward(net, x, relu=exact_relu, mx=exact_mx):
    return W.forward(net, x, relu, mx)


def _batches(net, X, bs):
    return (X[i:i + bs].to(net.dev, net.dtype) for i in range(0, len(X), bs))


def logits(net, X, relu=exact_relu, mx=exact_mx, bs=50):
    import torch
    with torch.no_grad():
        return torch.cat([forward(net, x, relu, mx).double().cpu() for x in _batches(net, X, bs)]).nan_to_num().numpy()


def site_amax(net, X, bs=50, lmax=None):
    """{site: per-channel max |input|} of the float network (mp sites: the comparison's difference); `lmax` (a list):
    each batch's largest |logit| appended."""
    out = {}
    for x in _batches(net, X, bs):
        top, logit = ranges.maxima(net, [x], augment=False)
        out = {k: np.maximum(out.get(k, v), v) for k, v in top.items()}
        if lmax is not None:
            lmax.append(logit)
    return out


def density(net, X, B, bs=50):
    """{site: density of x = t / B on [-1, 1]} (NB bins) of the float network, the sites of `B`."""
    rho = fit.densities(net, X.to(net.dev, net.dtype), {s: B.get(s, 1.0) for s in net.arch.sites}, bs)
    return {s: v for s, v in rho.items() if s in B}


def constants(net, act, X, dead=(), bs=50):
    """Set act.shift (the pool's comparisons) and act.rs (the ReLU sites): convnet.fit.constants."""
    act.shift, act.rs = {}, {}
    new = SimpleNamespace(float=act, float_max=act.mx)
    fit.constants(net, new, X.to(net.dev, net.dtype), dead, bs)
    act.shift, act.rs = new.pool_shift, new.shift


def scales(amax, margin=1.5, mp_margin=1.25, floor=0.1, pool="max"):
    from perseus.examples.resnet18.lowdepth import scales as new
    return new(models.arch_of(models.checkpoints()["resnet18"].config), amax, margin, mp_margin, floor, pool)


def calibrate_orig(sd=None, r2=31, r1=15, mp_degs=(15, 7, 7), mp_eps=1 / 128, margin=1.5, mp_margin=1.25, floor=0.1,
                   form="free", consts=True, dead=(), n_scale=2000, n_density=500, n_fit=1500, dev="cpu", dtype=None,
                   bs=50, X=None, log=print, series_eval=None, site_specs=(), hold=(), mp_sites=(), amax_more=None,
                   lmax_more=(0.0, 0), pool="max"):
    kw = {k: v for k, v in locals().items() if k != "sd"}
    from perseus.examples.resnet18 import lowdepth, weights
    sd = weights.state_dict() if sd is None else sd
    return lowdepth.calibrate_orig(network(*blocks(sd), size=224, pool=True), **kw)


def spare_tail(spec, blks, dead=()):
    """The value (per channel, true units) the last map holds in the grid's spare slots (Network.__init__)."""
    act = series(spec)
    s = act.empty(0.0, "stem")
    if len(dead):
        s = np.array(np.broadcast_to(s, np.shape(act.scales["stem"])))
        s[list(dead)] = 0.0
    for p, _s, _c1, _c2, sh in blks:
        s = act.empty(0.0 if sh is not None else s, p + ".a2")
    return s


# ── model.py, run.py: activation hooks, the network ──
def relu_act(section):
    """resnet.relu_act, with the max-pool comparisons (sites mp.*) on their own composite when the section has one
    ("mp": {"stages": ...}). `act.mp_stages`: those stages (None: the ReLUs')."""
    act0, stages, B = ladder_act(section)
    act0.mp_stages = None
    if not section.get("mp"):
        return act0, stages, B
    act1, mp_stages, _ = ladder_act({**section, "stages": section["mp"]["stages"], "sites": {}})

    def act(ops, xs, site, gain=1.0, geom=None):
        return (act1 if site.startswith("mp.") else act0)(ops, xs, site, gain, geom)
    act.mp_stages = mp_stages
    return act, stages, B


def lp_act(spec):
    """The activations of the configs.json "lp" section: each ReLU site its own Chebyshev series, the pool's comparisons
    a composite sign (`act.mp_stages`)."""
    s = series(spec)

    def act(ops, xs, site, gain=1.0, geom=None):
        return (s.compare if site.startswith("mp.") else s)(ops, xs, site, gain)
    act.mp_stages = [(np.asarray(c, dtype=np.float64), h) for c, h in s.pool_stages]
    return act


def stem_s2d(W):
    """The 7 x 7 / stride-2 stem (64, 3, 7, 7) as a 3 x 3 conv from the space-to-depth-4 input to the four stride-2
    phases of its output (convnet.layouts.paired.stem_on_depth)."""
    return stem_on_depth(W, 2, 2)


def s2d4(img):
    """(3, 224, 224) -> (48, 56, 56): channel c 16 + 4 r + s holds pixel (4 h + r, 4 w + s)."""
    return to_depth(np.reshape(img, (3, 224, 224)), 4)


def guarded(lg, bound):
    """The class of each row of decrypted logits, -1 where a logit is not finite or past `bound` (None: argmax)."""
    cls = lg.argmax(1)
    if bound is not None:
        cls[~(np.isfinite(lg).all(1) & (np.abs(np.nan_to_num(lg, nan=np.inf)).max(1) <= bound))] = -1
    return cls


class _Hook(Hook):
    """The hook with the "lp" section's constants, held blocks and what its series make of the spare slots."""

    def __init__(self, fn, sites, scales, lp):
        super().__init__(fn, sites, scales)
        self.lp, self.pool_scale = None, 2.0 * self.scales["stem"]
        if lp is None:              # the pool on 2 B_stem, the stem ReLU reading 2 m
            return
        self.lp, B_mp = series(lp), np.asarray(lp["mp"]["B"], dtype=np.float64)
        self.pool_scale = B_mp if lp.get("pool") == "own" else self.scales["stem"]
        assert np.allclose(B_mp, self.pool_scale, rtol=1e-12), "lp: the pool reads B_stem"
        self.shift, self.pool_shift = self.lp.shift, self.lp.pool_shift
        self.join_in_step, self.hold = True, self.lp.hold

    def empty(self, v, site):
        return 0.0 if self.lp is None else self.lp.empty(v, site)

    def reorder(self, order, sites):
        out = super().reorder(order, sites)
        out.lp = self.lp and self.lp.reorder(order, sites)
        return out


class ResNet18(Staged):
    bank, conv_step, hold = at("net.layout.bank"), at("net.conv_step"), at("net.act.hold")
    mp_shift, relu_shift, k_late = at("net.pool_shift"), at("net.shift"), at("net.k_late")
    pool_steps = at("net.layout.sums")

    def __init__(self, sd, act=relu_exact, slots=1 << 15, scales=None, one_stage=True, n1=None, cplx=True,
                 stream=(), conv_step=False, lp=None, fold=False, dead=(), pool_late=False, head_copies=False):
        """`cplx`: two real ciphertexts to a complex one between the ReLUs. `stream`: the convs whose plaintexts stream
        as coefficient rows, "all" or name prefixes. `lp`: the configs.json "lp" section (its scales in `scales`).
        `n1`: every conv's baby steps. `fold`, `head_copies`: convnet.layouts.paired.Paired's; `dead`, `pool_late`,
        `conv_step`: convnet.network.Network's."""
        w = network(*blocks(sd), size=224, pool=True)
        layout = Paired(w.arch, slots, fold, stream or (), head_copies, cplx, n1)
        self.net = Network(w, _Hook(act, w.arch.sites, scales, lp), layout, one_stage=one_stage, dead=dead,
                           pool_late=pool_late, conv_step=conv_step)
        if self.bank is not None:
            from perseus.settings import switch
            self.bank.load_tags(switch("R18_TAG_CACHE"))
        self.one_stage, self.cplx, self.head_copies = one_stage, cplx, head_copies
        self.stem_double = lp is None
        self.join_relu = lp is not None
        self.g_ph, self.n_ph, self.n_cls = layout.geom("stem"), layout._reals("stem"), w.arch.classes
        self.blocks = [(n, *ms, sh, layout.geom(sites[-1])) for n, sites, ms, sh in self.net.blocks]
        self.g_out = self.blocks[-1][-1]
        if head_copies:
            h, self.compact, self.fc = layout.copies, None, None
            self.rep_steps, self.hc_masks, self.hc_fc = h.repeat, h.masks, h.fc
            self.hc_sum, self.hc_bias = h.gather, h.bias
            self.hc_plan = {"p": h.gather[0], "babies": [k for k, _v in h.fc], "copies": 1 << len(h.gather)}
        else:
            self.compact, self.fc, self.rep_steps = layout.compact, layout.fc, layout.repeat

    def block_stage(self, ops, xs, bi):
        return super().block_stage(ops, xs, bi)

    @property
    def k_pool(self):
        return 1.0 if self.net.twice else self.net.k_pool

    def maps(self):
        return self.net.convs() + ([] if self.head_copies else [self.compact, self.fc])

    def rotation_groups(self):
        """The step lists rotated together (each map's hoisted baby steps of one input), mod slots."""
        return self.net.rotation_groups()

    def stats(self):
        out = {"stem": self.stem.stats()}
        for name, m1, m2, msh, _g in self.blocks:
            out.update({name + s: m.stats() for s, m in ((".c1", m1), (".c2", m2), (".sc", msh)) if m is not None})
        if self.head_copies:
            return {**out, "head": {"pts": len(self.hc_masks) + len(self.hc_fc), **self.hc_plan}}
        return {**out, "head.compact": self.compact.stats(), "head.fc": self.fc.stats()}
