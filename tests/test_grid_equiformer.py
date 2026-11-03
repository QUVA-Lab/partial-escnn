"""Equiformer blocks on grids (escnn2.grid_equiformer). Port of benchmarks/test_grid_equiformer.py."""

import numpy as np
import pytest
import torch
from escnn.group import directsum
from escnn.nn import FieldType, GeometricTensor

from escnn2 import gspaces as g2
from escnn2.grid_equiformer import GridEquiformerBlock
from escnn2.pointconv.equiformer import EquivariantLayerNorm
from networks.networks_grid import SteerableGridNet
from _helpers import maps_of, randomise, rel

Q = np.pi / 2
CASES = {
    "O2": (lambda: g2.flipRot2dOnR2(-1), 9, [((0, Q),), ((1, 0.0),), ((1, Q),)]),
    "SO2": (lambda: g2.rot2dOnR2(-1), 9, [(Q,), (2 * Q,)]),
    "O3": (g2.flipRot3dOnR3, 5, [((0, Q * np.array([0.0, 0, 1])), "EV"), ((0, Q * np.array([1.0, 0, 0])), "EV"),
                                 ((1, np.zeros(3)), "EV")]),
}


def field_type(gs, n):
    G = gs.fibergroup
    return FieldType(gs, [directsum([G.irrep(*i) for i in G.bl_irreps(1)])] * n)


def equivariance_error(block, gs, elements, size):
    G = gs.fibergroup
    x = GeometricTensor(torch.randn((2, block.in_type.size) + (size,) * gs.dimensionality), block.in_type)
    y = block(x)
    return max(rel(block(x.transform(G.element(*e))).tensor, y.transform(G.element(*e)).tensor) for e in elements)


def test_layer_norm_on_grid():
    """Layer norm on a grid = the point layer norm per position."""
    t = field_type(g2.flipRot2dOnR2(-1), 3)
    ln = EquivariantLayerNorm(t)
    with torch.no_grad():
        for p in ln.parameters():
            p.add_(0.3 * torch.randn_like(p))
    x = torch.randn(2, t.size, 5, 4)
    ref = ln.normalise(x.permute(0, 2, 3, 1).reshape(-1, t.size)).reshape(2, 5, 4, t.size).permute(0, 3, 1, 2)
    assert rel(ln.normalise(x), ref) < 1e-6


@pytest.mark.parametrize("learn", [False, True], ids=["fixed", "learnable-uniform"])
@pytest.mark.parametrize("group", list(CASES))
def test_block(group, learn, lid):
    mk, size, elements = CASES[group]
    gs = mk()
    block = GridEquiformerBlock(field_type(gs, 4), heads=2, learnable_eq=learn, L=2, L_out=4, layer_id=lid())
    assert equivariance_error(block, gs, elements, size) < 1e-5
    if learn:
        maps = maps_of(block)
        assert len(maps) == 1, "one likelihood for attention and feed-forward"
        randomise(block, 0.3)
        assert equivariance_error(block, gs, elements, size) > 1e-3, "non-uniform likelihood breaks equivariance"
        x = torch.randn((2, block.in_type.size) + (size,) * gs.dimensionality)
        block(GeometricTensor(x, block.in_type)).tensor.square().sum().backward()
        g = maps[0]._leaf().grad
        assert g is not None and float(g.abs().sum()) > 0, "gradient reaches the likelihood"


@pytest.mark.cuda
@pytest.mark.parametrize("learn", [False, True], ids=["fixed", "learnable"])
def test_compiled_core_equals_eager(learn, lid):
    gs = g2.flipRot2dOnR2(-1)
    block = GridEquiformerBlock(field_type(gs, 4), heads=2, learnable_eq=learn, L=2, L_out=4, layer_id=lid(),
                                checkpoint=True).cuda()
    if learn:
        randomise(block, 0.3)
    x = torch.randn(4, block.in_type.size, 16, 16, device="cuda")
    outs, grads = [], []
    for compiled in (False, True):
        if compiled:
            block.compile_core()
        block.zero_grad(set_to_none=True)
        y = block(GeometricTensor(x, block.in_type)).tensor
        y.square().sum().backward()
        outs.append(y.detach())
        grads.append(torch.cat([p.grad.flatten() for p in block.parameters() if p.grad is not None]))
    assert rel(outs[1], outs[0]) < 1e-4
    assert rel(grads[1], grads[0]) < 1e-3


@pytest.mark.parametrize("dim,group,size", [(2, "O2", 29), (3, "O3", 13)])
def test_network(dim, group, size, device, iteration):
    net = SteerableGridNet(dim=dim, group=group, channels=4, stages=2, layer="equiformer", learn_eq=True,
                           iteration=iteration()).to(device).eval()
    x = torch.randn((2, 1) + (size,) * dim, device=device)
    with torch.no_grad():
        feat = lambda v: net.final(net.blocks(GeometricTensor(v, net.in_type))).tensor.flatten(2).mean(-1)  # noqa: E731
        f, f2, fr = feat(x), feat(torch.randn_like(x)), feat(torch.rot90(x, 1, (2, 3)))
    assert float((fr - f).abs().max() / (f2 - f).abs().max()) < 1e-3, "invariant under a 90-degree rotation"
    net.train()
    for compiled in ([False, True] if device == "cuda" else [False]):
        if compiled:
            net.compile_cores()
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        loss = torch.nn.functional.cross_entropy(net(x), torch.randint(0, 10, (2,), device=device))
        opt.zero_grad()
        loss.backward()
        opt.step()
        assert torch.isfinite(loss)
