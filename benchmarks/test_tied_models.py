"""Tied symmetry breaking (escnn2.tied_breaking) in every learnt network the experiment scripts build.

    cd benchmarks
    python test_tied_models.py [--only NAME]      (CPU or GPU; GPU recommended for the point networks)

The networks of the experiments in the main and transformer reports, built as the scripts' ``create_network`` /
``build_model`` do (small widths): SteerableCNN O(2) and SO(2)-restricted (double_mnist, medical_mnist2d 2D),
SteerableCNN3D and SteerableCNN3DResnet O(3) (medical_mnist2d 3D), SteerableGridNet
conv / attention / equiformer (--net grid*), SteerablePointNet conv / attention / equiformer (modelnet_points,
point_tasks) and SteerableViT (image_vit). For each:

1. uniform likelihoods: the tied network computes the same output as the untied one
2. non-uniform likelihoods: every learnt layer that can break symmetry is tied -- its tied kernel differs from
   the untied one (checked per layer: at network output small, randomly initialised networks can dampen kernel
   changes below any threshold). Layers whose untied kernel has no breaking part at all (e.g. a zero-initialised
   kernel, or maps whose basis has no lambda-dependent part) are counted separately
3. eval mode: the kernels cached by ``train(False)`` give the same output as live, tied expansions (the bug
   class where a cache bypassed the tying)
4. a tied training step is finite and gradients reach the likelihoods
"""

import argparse
import sys

import torch

import common  # noqa: F401  (sets up sys.path)
import escnn2.tied_breaking as tb
from escnn2.kernels.irreps_mapping import IrrepsMapFourierBLact, _RECOMPUTE_FT

DEV = "cuda" if torch.cuda.is_available() else "cpu"
OK = [True]
_IT = [80]


def it():
    _IT[0] += 1
    return _IT[0]


def check(cond, label, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {label}{': ' + detail if detail else ''}", flush=True)
    OK[0] &= bool(cond)


def maps_of(m):
    return list(dict.fromkeys(x for x in m.modules() if isinstance(x, IrrepsMapFourierBLact)))


def randomise(m, scale=0.3):
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for im in maps_of(m):
            leaf = im._leaf()
            leaf.add_(scale * torch.randn(leaf.shape, generator=g).to(leaf))
            _RECOMPUTE_FT[im] = True


# ---------------------------------------------------------------------------------- networks
def cnn2d(group, restrict, implicit=False):
    def make():
        from networks.networks_cnn import SteerableCNN
        return SteerableCNN.from_group(group, mnist_type="double", restrict=restrict, n_classes=100, learn_eq=True,
                                       one_eq=False, iteration=it(), L_in=2, L_out=4, implicit=implicit)

    return make, lambda: ((torch.randn(2, 1, 56, 56),), {})


def cnn3d(resnet):
    def make():
        from networks.networks_cnn import SteerableCNN3D, SteerableCNN3DResnet
        cls = SteerableCNN3DResnet if resnet else SteerableCNN3D
        return cls.from_group("O3", mnist_type="single", n_classes=11, n_channels=1, learn_eq=True, one_eq=False,
                              channels=2, iteration=it(), L_in=2, L_out=4)

    return make, lambda: ((torch.randn(2, 1, 28, 28, 28),), {})


def mlp():
    def make():
        from networks.networks import O2SteerableMLP
        return O2SteerableMLP(2, learn_eq=True, one_eq=False, iteration=it())

    return make, lambda: ((torch.randn(8, 2),), {})


def grid(layer, dim):
    def make():
        from networks.networks_grid import SteerableGridNet
        return SteerableGridNet(dim=dim, group="O2" if dim == 2 else "O3", n_classes=10, channels=2, stages=2,
                                layer=layer, heads=2, learn_eq=True, iteration=it(), dropout=0.0)

    size = (20, 20) if dim == 2 else (12, 12, 12)
    return make, lambda: ((torch.randn((2, 1) + size),), {})


def point(layer):
    def make():
        from networks.networks_point import SteerablePointNet
        return SteerablePointNet(group="O3", n_classes=5, channels=2, learn_eq=True, L_in=2, L_out=4, iteration=it(),
                                 layer=layer, heads=2, dropout=0.0)

    def data():
        g = torch.Generator().manual_seed(0)
        n = 256
        pos = torch.randn(2 * n, 3, generator=g)
        pos = pos / pos.norm(dim=1, keepdim=True) * torch.rand(2 * n, 1, generator=g)
        normal = torch.nn.functional.normalize(torch.randn(2 * n, 3, generator=g), dim=1)
        return (pos, normal, torch.arange(2).repeat_interleave(n)), dict(n_clouds=2)
    return make, data


def vit():
    def make():
        from networks.networks_vit import SteerableViT
        return SteerableViT(group="O2", n_classes=10, image_size=32, patch=8, fields=8, depth=2, learn_eq=True,
                            iteration=it(), dropout=0.0)

    return make, lambda: ((torch.randn(2, 3, 32, 32),), {})


NETWORKS = {
    "SteerableCNN O(2)": cnn2d("O2", False), "SteerableCNN SO(2) restricted": cnn2d("SO2", True),
    "SteerableCNN3D O(3)": cnn3d(False), "SteerableCNN3DResnet O(3)": cnn3d(True),
    "grid conv 2D": grid("conv", 2), "grid attention 2D": grid("attention", 2), "grid equiformer 2D": grid("equiformer", 2),
    "grid conv 3D": grid("conv", 3),
    "point conv": point("conv"), "point attention": point("attention"), "point equiformer": point("equiformer"),
    "ViT": vit(),
}

KERNEL_TYPES = None


def kernel_modules(model):
    """Modules that cache an expanded kernel in eval mode."""
    global KERNEL_TYPES
    if KERNEL_TYPES is None:
        from escnn2.linear import Linear
        from escnn2.pointconv.rd_point_convolution import _RdPointConv
        from escnn2.rd_convolution import _RdConv
        KERNEL_TYPES = (_RdConv, Linear, _RdPointConv)
    return [m for m in model.modules() if isinstance(m, KERNEL_TYPES)]


def learnt_layers(model):
    """(module, raw expansion) for every layer with a likelihood: the functions tied_breaking.tied wraps."""
    from escnn2.linear import Linear
    from escnn2.pointconv.point_attention import DepthwisePointKernel
    from escnn2.pointconv.rd_point_convolution import _RdPointConv
    from escnn2.rd_convolution import _RdConv
    out = []
    for m in model.modules():
        if not tb._maps(m):
            continue
        if isinstance(m, _RdConv):
            out.append((m, lambda m=m: m.basisexpansion(m.weights, m.grid.type(m.weights.dtype).to(m.weights.device))))
        elif isinstance(m, Linear):
            out.append((m, lambda m=m: m.basisexpansion(m.weights, m._point)))
        elif isinstance(m, _RdPointConv):
            out.append((m, lambda m=m: m.basissampler.expand_on_probe(m.weights)))
        elif isinstance(m, DepthwisePointKernel):
            out.append((m, m._filters_raw))
    return out


def forward(model, data):
    args, kw = data
    out = model(*[a.to(DEV) for a in args], **kw)
    return out.tensor if hasattr(out, "tensor") else out


def run(name, make, data_fn):
    print(f"--- {name}", flush=True)
    tb.TIED_BREAKING = None
    torch.manual_seed(0)
    try:
        model = make().to(DEV)
    except Exception as e:  # noqa: BLE001
        check(False, "builds", f"{type(e).__name__}: {e}")
        return
    data = data_fn()

    def live(alpha):
        """Kernels expanded live (kernel modules in train mode), everything else in eval mode."""
        tb.TIED_BREAKING = alpha
        model.eval()
        for m in kernel_modules(model):
            m.train()
        with torch.no_grad():
            return forward(model, data)

    out_u, out_t = live(None), live(0.1)
    d = float((out_t - out_u).abs().max() / out_u.abs().max().clamp_min(1e-12))
    check(d < 1e-4, "1. uniform: tied = untied", f"{d:.1e}")

    randomise(model)
    out_u, out_t = live(None), live(0.1)
    model.train()
    diffs, no_breaking, untied_ok = [], 0, True
    with torch.no_grad():
        for m, raw in learnt_layers(model):
            tb.TIED_BREAKING = None
            K = raw().float()
            frac = tb.breaking_fraction(m, raw)                     # untied ||K - K_0|| / ||K||
            tb.TIED_BREAKING = 0.1
            Kt = tb.tied(m, raw).float()
            d = float((Kt - K).norm() / K.norm().clamp_min(1e-12))
            if frac < 1e-5 and d < 1e-5:
                no_breaking += 1                                    # nothing to tie: K = K_0 tied or not
            else:
                diffs.append(d)
    tb.TIED_BREAKING = None
    detail = (f"{len(diffs)} layers, kernel change {min(diffs):.1e} .. {max(diffs):.1e}" if diffs else "no breaking layers")
    check(len(diffs) > 0 and min(diffs) > 1e-3, "2. non-uniform: every learnt layer that can break symmetry is tied",
          detail + f"; {no_breaking} layers without a breaking part (K = K_0 untied too)")

    tb.TIED_BREAKING = 0.1
    model.eval()                                                    # builds the eval caches (tied)
    with torch.no_grad():
        out_cached = forward(model, data)
    d = float((out_cached - out_t).abs().max() / out_t.abs().max().clamp_min(1e-12))
    check(d < 1e-4, "3. eval caches = live tied expansions", f"{d:.1e}")

    model.train()
    for im in maps_of(model):
        _RECOMPUTE_FT[im] = True
    out = forward(model, data)
    loss = out.float().square().mean()
    model.zero_grad(set_to_none=True)
    loss.backward()
    grads = [im._leaf().grad for im in maps_of(model)]
    ok = bool(torch.isfinite(loss)) and all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters())
    reach = sum(g is not None and float(g.abs().sum()) > 0 for g in grads)
    check(ok and reach > 0, "4. tied training step finite, gradients reach the likelihoods",
          f"{reach}/{len(grads)} likelihoods")
    tb.TIED_BREAKING = None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    for name, (make, data_fn) in NETWORKS.items():
        if a.only and a.only.lower() not in name.lower():
            continue
        run(name, make, data_fn)
    print("ALL PASS" if OK[0] else "SOME FAILED")
    sys.exit(0 if OK[0] else 1)
