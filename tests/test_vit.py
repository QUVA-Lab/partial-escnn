"""Patch-based steerable ViT (escnn2.vit, networks/networks_vit.py). Port of benchmarks/test_vit.py."""

import numpy as np
import pytest
import torch
from escnn.group import directsum
from escnn.nn import FieldType, GeometricTensor

from escnn2 import gspaces as g2
from escnn2.vit import RelativePositionBias, SteerableViTBlock
from networks.networks_vit import SteerableViT
from _helpers import maps_of, randomise, rel

GROUPS = {"O2": (lambda: g2.flipRot2dOnR2(-1), [((0, np.pi / 2),), ((1, 0.0),)]),
          "SO2": (lambda: g2.rot2dOnR2(-1), [(np.pi / 2,), (np.pi,)]),
          "D4": (lambda: g2.flipRot2dOnR2(4), [((0, 1),), ((1, 0),)]),
          "C8": (lambda: g2.rot2dOnR2(8), [(2,), (4,)])}


def token_type(gs, n):
    G = gs.fibergroup
    return FieldType(gs, [directsum([G.irrep(*i) for i in G.bl_irreps(1)])] * n)


@pytest.mark.parametrize("learn", [False, True], ids=["fixed", "learnable"])
def test_position_bias(learn, lid):
    gs = g2.flipRot2dOnR2(-1)
    T = 4
    pb = RelativePositionBias(gs, 2, T, learnable_eq=learn, L=2, L_out=4, layer_id=lid())
    with torch.no_grad():
        pb.kernel.weights.normal_()
    Fk = pb.filter().detach()
    bias = pb().detach()
    i, j = 1 * T + 2, 3 * T + 0                                     # tokens (1, 2) and (3, 0): offset (2, -2)
    assert torch.equal(bias[:, i, j], Fk[:, 2 + T - 1, -2 + T - 1]), "entry = kernel at p_j - p_i"
    assert max(rel(torch.rot90(Fk, 1, (1, 2)), Fk), rel(torch.flip(Fk, (2,)), Fk)) < 1e-6, \
        "kernel invariant under 90 degrees and mirrors"
    if learn:
        randomise(pb)
        Fk = pb.filter().detach()
        assert rel(torch.rot90(Fk, 1, (1, 2)), Fk) > 1e-2, "non-uniform likelihood: kernel direction-dependent"


def test_core_equals_reference(lid):
    gs = g2.flipRot2dOnR2(-1)
    t = token_type(gs, 4)
    block = SteerableViTBlock(t, 3, heads=2, learnable_eq=True, L=2, L_out=4, layer_id=lid())
    randomise(block)
    with torch.no_grad():
        block.pos.kernel.weights.normal_()
    x = torch.randn(2, t.size, 3, 3)
    Wq, Wk, Wv, bv, Wo, bo, bias, W1, b1, W2, b2 = [e.detach() if e is not None else None for e in block.expand()]
    with torch.no_grad():
        y = block.core(x, Wq, Wk, Wv, bv, Wo, bo, bias, W1, b1, W2, b2)
        h = block.norm1.normalise(x).flatten(2)                         # (B, C, N)
        q, k, v = Wq @ h, Wk @ h, Wv @ h + bv[None, :, None]
        dh = t.size // 2
        out = torch.zeros_like(v)
        for hd in range(2):
            c = slice(hd * dh, (hd + 1) * dh)
            logits = torch.einsum("bci,bcj->bij", q[:, c], k[:, c]) / dh ** 0.5 + bias[hd]
            out[:, c] = torch.einsum("bij,bcj->bci", torch.softmax(logits, -1), v[:, c])
        x1 = x + (Wo @ out + bo[None, :, None]).view_as(x)
        z = W1 @ block.norm2.normalise(x1).flatten(2) + b1[None, :, None]
        z = block.act(GeometricTensor(z.view(2, -1, 3, 3), block.act.in_type)).tensor.flatten(2)
        ref = x1 + (W2 @ z + b2[None, :, None]).view_as(x)
    assert rel(y, ref) < 1e-5


@pytest.mark.parametrize("learn", [False, True], ids=["fixed", "learnable"])
@pytest.mark.parametrize("group", list(GROUPS))
def test_block_equivariance(group, learn, lid):
    make_gs, elements = GROUPS[group]
    gs = make_gs()
    G = gs.fibergroup
    t = token_type(gs, 4)
    block = SteerableViTBlock(t, 4, heads=2, learnable_eq=learn, L=2, L_out=4, layer_id=lid())
    with torch.no_grad():
        block.pos.kernel.weights.normal_()
    x = GeometricTensor(torch.randn(2, t.size, 4, 4), t)

    def err():
        y = block(x)
        return max(rel(block(x.transform(G.element(*e))).tensor, y.transform(G.element(*e)).tensor) for e in elements)

    assert err() < 1e-5
    if learn:
        maps = maps_of(block)
        assert len(maps) == 1, "one likelihood per block"
        randomise(block)
        assert err() > 1e-3, "non-uniform likelihood breaks equivariance"
        block.zero_grad()
        block(x).tensor.square().sum().backward()
        g = maps[0]._leaf().grad
        assert g is not None and float(g.abs().sum()) > 0
        assert block.pos.kernel.weights.grad.abs().sum() > 0


@pytest.mark.parametrize("learn", [False, True], ids=["fixed", "learnable-uniform"])
@pytest.mark.parametrize("group", ["O2", "D4"])
def test_network_invariant(group, learn, device, iteration):
    net = SteerableViT(group=group, image_size=32, patch=8, fields=8, depth=2, learn_eq=learn,
                       iteration=iteration()).to(device).eval()
    x = torch.randn(4, 3, 32, 32, device=device)
    with torch.no_grad():
        f = net.features(x)
        err = max(float((net.features(xr) - f).abs().max() / f.abs().max())
                  for xr in (torch.rot90(x, 1, (2, 3)), torch.flip(x, (3,))))
    assert err < 1e-4, "invariant to 90 degrees and mirrors"


@pytest.mark.parametrize("group,learn", [("trivial", False), ("O2", True)])
def test_network_training_step(group, learn, device, iteration):
    net = SteerableViT(group=group, image_size=32, patch=8, fields=8, depth=2, learn_eq=learn,
                       iteration=iteration()).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    loss = torch.nn.functional.cross_entropy(net(torch.randn(4, 3, 32, 32, device=device)),
                                             torch.randint(0, 10, (4,), device=device))
    opt.zero_grad()
    loss.backward()
    opt.step()
    assert torch.isfinite(loss)


@pytest.mark.cuda
def test_compiled_core_equals_eager(lid):
    gs = g2.flipRot2dOnR2(-1)
    t = token_type(gs, 8)
    block = SteerableViTBlock(t, 8, heads=4, learnable_eq=True, L=2, L_out=4, layer_id=lid()).cuda()
    randomise(block)
    x = torch.randn(4, t.size, 8, 8, device="cuda")
    outs, grads = [], []
    for compiled in (False, True):
        if compiled:
            block.compile_core()
        block.zero_grad(set_to_none=True)
        y = block(GeometricTensor(x, t)).tensor
        y.square().sum().backward()
        outs.append(y.detach())
        grads.append(torch.cat([p.grad.flatten() for p in block.parameters() if p.grad is not None]))
    assert rel(outs[1], outs[0]) < 1e-4
    assert rel(grads[1], grads[0]) < 1e-3
