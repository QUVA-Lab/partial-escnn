"""Equiformer-style blocks on grids (escnn2.grid_equiformer) and their regional compilation.

    cd benchmarks
    python test_grid_equiformer.py

1. the layer norm on a grid equals the point layer norm at every position
2. equivariance under the grid's symmetries (90-degree rotations, mirrors / the inversion): exact
   for fixed blocks and for learnable ones at the uniform start; 2D O(2), SO(2), 3D O(3)
3. a non-uniform learnt likelihood breaks it; the block has one likelihood, gradients reach it
4. the compiled core (torch.compile) equals the eager one: output and gradients (CUDA only)
5. networks_grid.SteerableGridNet(layer="equiformer"), 2D O(2) and 3D O(3), learnable at the uniform
   start: invariant features do not change under a 90-degree rotation of the input; a training step
   runs, also with compiled cores (CUDA only)
"""

import sys

import numpy as np
import torch

import common  # noqa: F401  (sets up sys.path)
from escnn.group import directsum
from escnn.nn import FieldType, GeometricTensor
from escnn2 import gspaces as g2
from escnn2.grid_equiformer import GridEquiformerBlock
from escnn2.kernels.irreps_mapping import IrrepsMapFourierBLact, _RECOMPUTE_FT
from networks.networks_grid import SteerableGridNet

torch.manual_seed(0)
CUDA = torch.cuda.is_available()
_LID = [56000]


def lid():
    _LID[0] += 10
    return _LID[0]


class Checker:
    def __init__(self):
        self.ok = True

    def __call__(self, cond, label, detail=""):
        print(f"  [{'PASS' if cond else 'FAIL'}] {label}{': ' + detail if detail else ''}")
        self.ok &= bool(cond)


def maps_of(module):
    return list(dict.fromkeys(m for m in module.modules() if isinstance(m, IrrepsMapFourierBLact)))


def randomise(module, scale=0.3):
    with torch.no_grad():
        for m in maps_of(module):
            leaf = m._leaf()
            leaf.add_(scale * torch.randn_like(leaf))
            _RECOMPUTE_FT[m] = True


def field_type(gs, n):
    G = gs.fibergroup
    return FieldType(gs, [directsum([G.irrep(*i) for i in G.bl_irreps(1)])] * n)


def rel(a, b):
    return float((a - b).abs().max() / b.abs().max().clamp(min=1e-12))


def grid_elements(name):
    """Elements that map the grid onto itself (arguments of ``G.element``)."""
    q = np.pi / 2
    if name == "O2":
        return [((0, q),), ((1, 0.0),), ((1, q),)]
    if name == "SO2":
        return [(q,), (2 * q,)]
    z, x = np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])
    return [((0, q * z), "EV"), ((0, q * x), "EV"), ((1, np.zeros(3)), "EV")]


def equivariance_error(block, gs, name, size):
    G = gs.fibergroup
    t = block.in_type
    x = GeometricTensor(torch.randn((2, t.size) + (size,) * gs.dimensionality), t)
    y = block(x)
    errs = []
    for e in grid_elements(name):
        el = G.element(*e)
        errs.append(rel(block(x.transform(el)).tensor, y.transform(el).tensor))
    return max(errs)


def test_layer_norm(check):
    print("1. layer norm on a grid = point layer norm per position")
    from escnn2.pointconv.equiformer import EquivariantLayerNorm
    t = field_type(g2.flipRot2dOnR2(-1), 3)
    ln = EquivariantLayerNorm(t)
    with torch.no_grad():
        for p in ln.parameters():
            p.add_(0.3 * torch.randn_like(p))
    x = torch.randn(2, t.size, 5, 4)
    ref = ln.normalise(x.permute(0, 2, 3, 1).reshape(-1, t.size)).reshape(2, 5, 4, t.size).permute(0, 3, 1, 2)
    check(rel(ln.normalise(x), ref) < 1e-6, "2D grid", f"rel {rel(ln.normalise(x), ref):.1e}")


def test_equivariance(check):
    print("2./3. equivariance; relaxation; one likelihood per block")
    cases = [("O2", g2.flipRot2dOnR2(-1), 9), ("SO2", g2.rot2dOnR2(-1), 9), ("O3", g2.flipRot3dOnR3(), 5)]
    for name, gs, size in cases:
        for learn in (False, True):
            block = GridEquiformerBlock(field_type(gs, 4), heads=2, learnable_eq=learn, L=2, L_out=4, layer_id=lid())
            err = equivariance_error(block, gs, name, size)
            check(err < 1e-5, f"{name} {'learnable (uniform)' if learn else 'fixed'}", f"rel {err:.1e}")
            if learn:
                maps = maps_of(block)
                check(len(maps) == 1, f"{name}: one likelihood for attention and feed-forward", f"{len(maps)}")
                randomise(block)
                err = equivariance_error(block, gs, name, size)
                check(err > 1e-3, f"{name}: non-uniform likelihood breaks equivariance", f"rel {err:.1e}")
                x = torch.randn((2, block.in_type.size) + (size,) * gs.dimensionality)
                block(GeometricTensor(x, block.in_type)).tensor.square().sum().backward()
                g = maps[0]._leaf().grad
                check(g is not None and float(g.abs().sum()) > 0, f"{name}: gradient reaches the likelihood")


def test_compiled(check):
    print("4. compiled core = eager core")
    if not CUDA:
        print("  (skipped: no CUDA)")
        return
    for learn in (False, True):
        gs = g2.flipRot2dOnR2(-1)
        block = GridEquiformerBlock(field_type(gs, 4), heads=2, learnable_eq=learn, L=2, L_out=4,
                                    layer_id=lid(), checkpoint=True).cuda()
        if learn:
            randomise(block)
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
        check(rel(outs[1], outs[0]) < 1e-4, f"{'learnable' if learn else 'fixed'}: output", f"rel {rel(outs[1], outs[0]):.1e}")
        check(rel(grads[1], grads[0]) < 1e-3, f"{'learnable' if learn else 'fixed'}: gradients", f"rel {rel(grads[1], grads[0]):.1e}")


def test_network(check):
    print("5. SteerableGridNet(layer='equiformer')")
    dev = "cuda" if CUDA else "cpu"
    for dim, group, size in ((2, "O2", 29), (3, "O3", 13)):
        net = SteerableGridNet(dim=dim, group=group, channels=4, stages=2, layer="equiformer", learn_eq=True,
                               iteration=560 + dim).to(dev).eval()
        x = torch.randn((2, 1) + (size,) * dim, device=dev)
        with torch.no_grad():
            feat = lambda v: net.final(net.blocks(GeometricTensor(v, net.in_type))).tensor.flatten(2).mean(-1)  # noqa: E731
            f, f2 = feat(x), feat(torch.randn_like(x))
            fr = feat(torch.rot90(x, 1, (2, 3)))
        r = float((fr - f).abs().max() / (f2 - f).abs().max())
        check(r < 1e-3, f"{dim}D {group}: invariant under a 90-degree rotation", f"change / spread {r:.1e}")
        net.train()
        variants = [False, True] if CUDA else [False]
        for compiled in variants:
            if compiled:
                net.compile_cores()
            opt = torch.optim.Adam(net.parameters(), lr=1e-3)
            y = torch.randint(0, 10, (2,), device=dev)
            loss = torch.nn.functional.cross_entropy(net(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            check(bool(torch.isfinite(loss)), f"{dim}D {group}: training step{' (compiled cores)' if compiled else ''}",
                  f"loss {float(loss):.3f}")


if __name__ == "__main__":
    check = Checker()
    test_layer_norm(check)
    test_equivariance(check)
    test_compiled(check)
    test_network(check)
    print("ALL PASS" if check.ok else "SOME FAILED")
    sys.exit(0 if check.ok else 1)
