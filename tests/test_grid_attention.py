"""Steerable local self-attention on grids (escnn2.grid_attention). Port of benchmarks/test_grid_attention.py.

1. the 2D layer equals a direct per-pixel reference (equal / unequal head widths, windows 3 and 5, both forms);
   form "input" gives the same gradients as form "keys"
2. equivariance under the grid's symmetries: fixed, and learnable at the uniform start (O(2), SO(2), O(3), SO(3))
3. a non-uniform learnt likelihood breaks it
4. query, key and value share one likelihood; gradients reach it and all three filters
5. checkpoint=True gives the same output and gradients
6. SteerableGridNet: invariant features under a 90-degree rotation, and a training step
"""

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from escnn.nn import FieldType, GeometricTensor

from escnn2 import gspaces as g2
from escnn2.grid_attention import R2Attention, R3Attention
from escnn2.kernels.irreps_mapping import _RECOMPUTE_FT
from networks.networks_grid import SteerableGridNet
from _helpers import grad_nonzero, grid_equivariance_error, maps_of, randomise, rel

Q = np.pi / 2
_Z, _X = np.array([0, 0, 1.0]), np.array([1.0, 0, 0])
GROUPS = {
    "O2": (lambda: g2.flipRot2dOnR2(-1), 2, [((0, Q),), ((0, 2 * Q),), ((1, 0.0),), ((1, Q),)]),
    "SO2": (lambda: g2.rot2dOnR2(-1), 2, [(Q,), (2 * Q,)]),
    "O3": (g2.flipRot3dOnR3, 3, [((0, Q * _Z), "EV"), ((0, Q * _X), "EV"), ((1, np.zeros(3)), "EV")]),
    "SO3": (g2.rot3dOnR3, 3, [(Q * _Z, "EV"), (Q * _X, "EV")]),
}


def setup(name):
    mk, dim, elements = GROUPS[name]
    gs = mk()
    vec = [gs.irrep(1, 1)] if name == "O2" else ([gs.irrep(1)] if name == "SO2" else [gs.basespace_action])
    in_t = FieldType(gs, [gs.trivial_repr] + vec)
    out_t = FieldType(gs, ([gs.trivial_repr] + vec) * 2)
    x = GeometricTensor(torch.randn((2, in_t.size) + (9,) * dim), in_t)
    return gs, dim, elements, vec, in_t, out_t, x


def make(dim, in_t, out_t, learn, lid, heads=2, checkpoint=False, kernel_size=3, form="auto"):
    cls = R2Attention if dim == 2 else R3Attention
    return cls(in_t, out_t, kernel_size=kernel_size, heads=heads, checkpoint=checkpoint, form=form,
               learnable_eq=learn, layer_id=lid(), L=2, L_out=4)


def reference_2d(layer, x):
    q = layer.query(x).tensor
    Fk, _ = layer.key.expand_parameters()
    Fv, b = layer.value.expand_parameters()
    B, I, H, W = x.tensor.shape
    k = layer.kernel_size
    patches = F.unfold(x.tensor, k, padding=k // 2).view(B, I, k * k, H, W)
    kk = torch.einsum("kin,binhw->bknhw", Fk.reshape(Fk.shape[0], I, -1), patches)
    vv = torch.einsum("oin,binhw->bonhw", Fv.reshape(Fv.shape[0], I, -1), patches)
    out = torch.zeros(B, Fv.shape[0], H, W)
    for h in range(layer.heads):
        kc = (layer.head_of_k == h).nonzero().flatten()
        vc = (layer.head_of_v == h).nonzero().flatten()
        a = torch.softmax((q[:, kc, None] * kk[:, kc]).sum(1) / np.sqrt(len(kc)), 1)
        out[:, vc] = (a[:, None] * vv[:, vc]).sum(2)
    return out + (b.view(1, -1, 1, 1) if b is not None else 0)


@pytest.mark.parametrize("form", ["keys", "input"])
@pytest.mark.parametrize("ks", [3, 5])
@pytest.mark.parametrize("group", ["O2", "SO2"])
def test_equals_reference_2d(group, ks, form, lid):
    gs, dim, _, _, in_t, out_t, x = setup(group)
    layer = make(dim, in_t, out_t, True, lid, kernel_size=ks, form=form)
    randomise(layer, 0.2)
    assert rel(layer(x).tensor, reference_2d(layer, x)) < 1e-5


@pytest.mark.parametrize("group", ["O2", "SO2"])
def test_input_form_same_gradients(group, lid):
    gs, dim, _, _, in_t, out_t, x = setup(group)
    grads = []
    keys = make(dim, in_t, out_t, True, lid, form="keys")
    randomise(keys, 0.2)
    inp = make(dim, in_t, out_t, True, lid, form="input")
    inp.load_state_dict(keys.state_dict())
    for layer in (keys, inp):
        for m in maps_of(layer):
            _RECOMPUTE_FT[m] = True
        layer.zero_grad()
        layer(x).tensor.square().sum().backward()
        grads.append({nm: p.grad.clone() for nm, p in layer.named_parameters() if p.grad is not None})
    assert grads[0].keys() == grads[1].keys()
    err = max(float((grads[1][nm] - g).abs().max() / g.abs().max().clamp(min=1e-12)) for nm, g in grads[0].items())
    assert err < 1e-4


@pytest.mark.parametrize("group", ["O2", "SO2"])
def test_equals_reference_unequal_heads(group, lid):
    gs, dim, _, vec, in_t, _, x = setup(group)
    uneven = FieldType(gs, [gs.trivial_repr] + vec * 3)          # heads of 1 + 2 and 2 + 2 channels
    layer = make(dim, in_t, uneven, True, lid, form="input")       # unequal widths: always the fallback
    randomise(layer, 0.2)
    assert not layer.dk and not layer.dv
    assert rel(layer(x).tensor, reference_2d(layer, x)) < 1e-5


@pytest.mark.parametrize("learn", [False, True], ids=["fixed", "learnable-uniform"])
@pytest.mark.parametrize("group", list(GROUPS))
def test_equivariant(group, learn, lid):
    gs, dim, elements, _, in_t, out_t, x = setup(group)
    layer = make(dim, in_t, out_t, learn, lid)
    layer.eval()
    G = gs.fibergroup
    assert max(grid_equivariance_error(layer, x, G.element(*el)) for el in elements) < 1e-4


@pytest.mark.parametrize("group", list(GROUPS))
def test_non_uniform_breaks(group, lid):
    gs, dim, elements, _, in_t, out_t, x = setup(group)
    layer = make(dim, in_t, out_t, True, lid)
    randomise(layer, 0.4)
    layer.eval()
    G = gs.fibergroup
    assert min(grid_equivariance_error(layer, x, G.element(*el)) for el in elements) > 1e-3


@pytest.mark.parametrize("group", list(GROUPS))
def test_shared_likelihood_gradients_checkpoint(group, lid):
    gs, dim, _, _, in_t, out_t, x = setup(group)
    layer = make(dim, in_t, out_t, True, lid)
    maps = maps_of(layer)
    assert {m.layer_id for m in maps} == {layer.layer_id}, "one likelihood for query, key and value"
    randomise(layer, 0.2)
    layer(x).tensor.square().sum().backward()
    assert all(grad_nonzero(m._leaf()) for m in maps)
    assert all(grad_nonzero(c.weights) for c in (layer.query, layer.key, layer.value))

    layer_c = make(dim, in_t, out_t, True, lid, checkpoint=True)
    layer_c.load_state_dict(layer.state_dict())
    for m in maps_of(layer_c) + maps:
        _RECOMPUTE_FT[m] = True
    for p in list(layer.parameters()) + list(layer_c.parameters()):
        p.grad = None
    y1 = layer(x).tensor
    y1.square().sum().backward()
    y2 = layer_c(x).tensor
    y2.square().sum().backward()
    g1 = torch.cat([p.grad.flatten() for p in layer.parameters() if p.grad is not None])
    g2_ = torch.cat([p.grad.flatten() for p in layer_c.parameters() if p.grad is not None])
    assert float((y1 - y2).abs().max()) < 1e-6
    assert g1.shape == g2_.shape and float((g1 - g2_).abs().max() / g1.abs().max()) < 1e-5


@pytest.mark.parametrize("learn", [False, True], ids=["fixed", "learnable"])
@pytest.mark.parametrize("layer", ["conv", "attention"])
@pytest.mark.parametrize("dim", [2, 3])
def test_network_invariant_features(dim, layer, learn, iteration):
    """Invariant features before the head (batch norm with batch statistics) do not change under a
    90-degree rotation, relative to their change between two inputs; and a training step runs."""
    group, size, el = (("O2", 25, ((0, Q),)) if dim == 2 else ("O3", 13, ((0, Q * _Z), "EV")))
    net = SteerableGridNet(dim=dim, group=group, n_classes=5, channels=2, stages=3, layer=layer, heads=2,
                           learn_eq=learn, iteration=iteration())
    feats = lambda inp: net.final(net.blocks(GeometricTensor(inp, net.in_type))).tensor.flatten(2).mean(-1)  # noqa: E731
    x = torch.randn((3, 1) + (size,) * dim)
    x2 = torch.randn((3, 1) + (size,) * dim)
    xg = GeometricTensor(x, net.in_type).transform(net.gspace.fibergroup.element(*el)).tensor
    with torch.no_grad():
        f, fg, f2 = feats(x), feats(xg), feats(x2)
    assert float((f - fg).abs().max() / (f - f2).abs().max()) < 1e-4
    net.train()
    loss = net(torch.randn((4, 1) + (size,) * dim)).square().mean()
    loss.backward()
    assert torch.isfinite(loss)
