"""Tied symmetry breaking in every learnt network the experiment scripts build (small widths).
Port of benchmarks/test_tied_models.py. For each network:

1. uniform likelihoods: the tied network computes the same output as the untied one
2. non-uniform likelihoods: every learnt layer that can break symmetry is tied (checked per layer)
3. eval mode: the kernels cached by train(False) = live, tied expansions
4. a tied training step is finite and gradients reach the likelihoods
"""

import pytest
import torch

import escnn2.tied_breaking as tb
from escnn2.kernels.irreps_mapping import _RECOMPUTE_FT
from escnn2.linear import Linear
from escnn2.pointconv.point_attention import DepthwisePointKernel
from escnn2.pointconv.rd_point_convolution import _RdPointConv
from escnn2.rd_convolution import _RdConv
from _helpers import maps_of, new_iteration, randomise

ALPHA = 0.1


def cnn2d(group, restrict):
    def make():
        from networks.networks_cnn import SteerableCNN
        return SteerableCNN.from_group(group, mnist_type="double", restrict=restrict, n_classes=100, learn_eq=True,
                                       one_eq=False, iteration=new_iteration(), L_in=2, L_out=4)
    return make, lambda: ((torch.randn(2, 1, 56, 56),), {})


def cnn3d(resnet):
    def make():
        from networks.networks_cnn import SteerableCNN3D, SteerableCNN3DResnet
        cls = SteerableCNN3DResnet if resnet else SteerableCNN3D
        return cls.from_group("O3", mnist_type="single", n_classes=11, n_channels=1, learn_eq=True, one_eq=False,
                              channels=2, iteration=new_iteration(), L_in=2, L_out=4)
    return make, lambda: ((torch.randn(2, 1, 28, 28, 28),), {})


def grid(layer, dim):
    def make():
        from networks.networks_grid import SteerableGridNet
        return SteerableGridNet(dim=dim, group="O2" if dim == 2 else "O3", n_classes=10, channels=2, stages=2,
                                layer=layer, heads=2, learn_eq=True, iteration=new_iteration(), dropout=0.0)
    size = (20, 20) if dim == 2 else (12, 12, 12)
    return make, lambda: ((torch.randn((2, 1) + size),), {})


def point(layer):
    def make():
        from networks.networks_point import SteerablePointNet
        return SteerablePointNet(group="O3", n_classes=5, channels=2, learn_eq=True, L_in=2, L_out=4,
                                 iteration=new_iteration(), layer=layer, heads=2, dropout=0.0)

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
                            iteration=new_iteration(), dropout=0.0)
    return make, lambda: ((torch.randn(2, 3, 32, 32),), {})


NETWORKS = {
    "SteerableCNN-O2": cnn2d("O2", False), "SteerableCNN-SO2-restricted": cnn2d("SO2", True),
    "SteerableCNN3D-O3": cnn3d(False), "SteerableCNN3DResnet-O3": cnn3d(True),
    "grid-conv-2D": grid("conv", 2), "grid-attention-2D": grid("attention", 2),
    "grid-equiformer-2D": grid("equiformer", 2), "grid-conv-3D": grid("conv", 3),
    "point-conv": point("conv"), "point-attention": point("attention"), "point-equiformer": point("equiformer"),
    "ViT": vit(),
}
SLOW = {"SteerableCNN3D-O3", "SteerableCNN3DResnet-O3", "point-attention", "point-equiformer"}
# exceed 28 GB of host memory on a CPU (OOM-killed after ~40 min even alone); run on a GPU node only
GPU_ONLY = {"SteerableCNN3D-O3", "SteerableCNN3DResnet-O3"}


def _marks(n):
    return ([pytest.mark.slow] if n in SLOW else []) + ([pytest.mark.cuda] if n in GPU_ONLY else [])


def kernel_modules(model):
    """Modules that cache an expanded kernel in eval mode."""
    return [m for m in model.modules() if isinstance(m, (_RdConv, Linear, _RdPointConv))]


def learnt_layers(model):
    """(module, raw expansion) for every layer with a likelihood: the functions tied_breaking.tied wraps."""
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


@pytest.mark.parametrize("name", [pytest.param(n, marks=_marks(n)) for n in NETWORKS])
def test_network_tied(name, device):
    make, data_fn = NETWORKS[name]
    tb.TIED_BREAKING = None
    torch.manual_seed(0)
    model = make().to(device)
    args, kw = data_fn()
    args = [a.to(device) for a in args]

    def forward():
        out = model(*args, **kw)
        return out.tensor if hasattr(out, "tensor") else out

    def live(alpha):
        """Kernels expanded live (kernel modules in train mode), everything else in eval mode."""
        tb.TIED_BREAKING = alpha
        model.eval()
        for m in kernel_modules(model):
            m.train()
        with torch.no_grad():
            return forward()

    out_u, out_t = live(None), live(ALPHA)
    assert float((out_t - out_u).abs().max() / out_u.abs().max().clamp_min(1e-12)) < 1e-4, "1. uniform: tied = untied"

    randomise(model, 0.3, torch.Generator().manual_seed(7))
    out_t = live(ALPHA)
    model.train()
    diffs = []
    with torch.no_grad():
        for m, raw in learnt_layers(model):
            tb.TIED_BREAKING = None
            K = raw().float()
            frac = tb.breaking_fraction(m, raw)                     # untied ||K - K_0|| / ||K||
            tb.TIED_BREAKING = ALPHA
            d = float((tb.tied(m, raw).float() - K).norm() / K.norm().clamp_min(1e-12))
            if not (frac < 1e-5 and d < 1e-5):                      # else nothing to tie: K = K_0 tied or not
                diffs.append(d)
    assert diffs and min(diffs) > 1e-3, f"2. every learnt layer that can break symmetry is tied: {diffs}"

    tb.TIED_BREAKING = ALPHA
    model.eval()                                                    # builds the eval caches (tied)
    with torch.no_grad():
        out_cached = forward()
    assert float((out_cached - out_t).abs().max() / out_t.abs().max().clamp_min(1e-12)) < 1e-4, \
        "3. eval caches = live tied expansions"

    model.train()
    for im in maps_of(model):
        _RECOMPUTE_FT[im] = True
    loss = forward().float().square().mean()
    model.zero_grad(set_to_none=True)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters())
    assert any(im._leaf().grad is not None and float(im._leaf().grad.abs().sum()) > 0 for im in maps_of(model)), \
        "4. gradients reach the likelihoods"
