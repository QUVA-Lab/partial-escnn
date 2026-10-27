"""The patch-based steerable ViT (escnn2.vit, networks/networks_vit.py).

    cd benchmarks
    python test_vit.py

1. relative position bias: entry (h, i, j) is the kernel at offset p_j - p_i; the kernel is invariant
   under the grid's rotations and mirrors for fixed equivariance and at the uniform start, and not with a
   non-uniform likelihood (it can become direction-dependent)
2. the block's core equals a direct reference (explicit per-head softmax with the bias)
3. block equivariance under 90-degree rotations and mirrors of the token grid: O(2), SO(2), D4, C8; fixed
   and learnable at the uniform start; a non-uniform likelihood breaks it; one likelihood per block shared
   by the position bias and the linear maps; gradients reach it
4. SteerableViT (O(2), D4): invariant features unchanged under 90-degree rotations and mirrors of the image
   (relative to the feature size), fixed and learnable at the uniform start; the trivial group (plain ViT)
   builds and trains; a training step runs
5. compiled cores equal eager ones, output and gradients (CUDA only)
"""

import sys

import numpy as np
import torch

import common  # noqa: F401  (sets up sys.path)
from escnn.group import directsum
from escnn.nn import FieldType, GeometricTensor
from escnn2 import gspaces as g2
from escnn2.kernels.irreps_mapping import IrrepsMapFourierBLact, _RECOMPUTE_FT
from escnn2.vit import RelativePositionBias, SteerableViTBlock
from networks.networks_vit import SteerableViT

torch.manual_seed(0)
CUDA = torch.cuda.is_available()
_LID = [58000]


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


def rel(a, b):
    return float((a - b).abs().max() / b.abs().max().clamp(min=1e-12))


GROUPS = {"O2": (lambda: g2.flipRot2dOnR2(-1), [((0, np.pi / 2),), ((1, 0.0),)]),
          "SO2": (lambda: g2.rot2dOnR2(-1), [(np.pi / 2,), (np.pi,)]),
          "D4": (lambda: g2.flipRot2dOnR2(4), [((0, 1),), ((1, 0),)]),
          "C8": (lambda: g2.rot2dOnR2(8), [(2,), (4,)])}


def token_type(gs, n):
    G = gs.fibergroup
    return FieldType(gs, [directsum([G.irrep(*i) for i in G.bl_irreps(1)])] * n)


def test_position_bias(check):
    print("1. relative position bias")
    gs = g2.flipRot2dOnR2(-1)
    T = 4
    for learn in (False, True):
        pb = RelativePositionBias(gs, 2, T, learnable_eq=learn, L=2, L_out=4, layer_id=lid())
        with torch.no_grad():
            pb.kernel.weights.normal_()
        Fk = pb.filter().detach()
        bias = pb().detach()
        i, j = 1 * T + 2, 3 * T + 0                                     # tokens (1, 2) and (3, 0): offset (2, -2)
        check(torch.equal(bias[:, i, j], Fk[:, 2 + T - 1, -2 + T - 1]), f"{'learnable' if learn else 'fixed'}: entry = kernel at p_j - p_i")
        err = max(rel(torch.rot90(Fk, 1, (1, 2)), Fk), rel(torch.flip(Fk, (2,)), Fk))
        check(err < 1e-6, f"{'learnable (uniform)' if learn else 'fixed'}: kernel invariant under 90° and mirror", f"{err:.1e}")
        if learn:
            randomise(pb)
            Fk = pb.filter().detach()
            err = rel(torch.rot90(Fk, 1, (1, 2)), Fk)
            check(err > 1e-2, "non-uniform likelihood: kernel direction-dependent", f"{err:.1e}")


def test_reference(check):
    print("2. core = direct reference")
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
    check(rel(y, ref) < 1e-5, "block core", f"{rel(y, ref):.1e}")


def test_block(check):
    print("3. block equivariance")
    for name, (make_gs, elements) in GROUPS.items():
        gs = make_gs()
        G = gs.fibergroup
        t = token_type(gs, 4)
        for learn in (False, True):
            block = SteerableViTBlock(t, 4, heads=2, learnable_eq=learn, L=2, L_out=4, layer_id=lid())
            with torch.no_grad():
                block.pos.kernel.weights.normal_()
            x = GeometricTensor(torch.randn(2, t.size, 4, 4), t)

            def err():
                y = block(x)
                return max(rel(block(x.transform(G.element(*e))).tensor, y.transform(G.element(*e)).tensor) for e in elements)
            e0 = err()
            check(e0 < 1e-5, f"{name} {'learnable (uniform)' if learn else 'fixed'}", f"{e0:.1e}")
            if learn:
                maps = maps_of(block)
                check(len(maps) == 1, f"{name}: one likelihood per block", f"{len(maps)}")
                randomise(block)
                e1 = err()
                check(e1 > 1e-3, f"{name}: non-uniform likelihood breaks equivariance", f"{e1:.1e}")
                block.zero_grad()
                block(x).tensor.square().sum().backward()
                g = maps[0]._leaf().grad
                check(g is not None and float(g.abs().sum()) > 0 and block.pos.kernel.weights.grad.abs().sum() > 0,
                      f"{name}: gradients reach the likelihood and the position kernel")


def test_network(check):
    print("4. SteerableViT")
    dev = "cuda" if CUDA else "cpu"
    for group in ("O2", "D4"):
        for learn in (False, True):
            net = SteerableViT(group=group, image_size=32, patch=8, fields=8, depth=2, learn_eq=learn,
                               iteration=580 + 2 * len(group) + learn).to(dev).eval()
            x = torch.randn(4, 3, 32, 32, device=dev)
            with torch.no_grad():
                f = net.features(x)
                err = max(float((net.features(xr) - f).abs().max() / f.abs().max())
                          for xr in (torch.rot90(x, 1, (2, 3)), torch.flip(x, (3,))))
            check(err < 1e-4, f"{group} {'learnable (uniform)' if learn else 'fixed'}: invariant to 90° and mirrors", f"{err:.1e}")
    for group, learn in (("trivial", False), ("O2", True)):
        net = SteerableViT(group=group, image_size=32, patch=8, fields=8, depth=2, learn_eq=learn, iteration=590 + learn).to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        loss = torch.nn.functional.cross_entropy(net(torch.randn(4, 3, 32, 32, device=dev)), torch.randint(0, 10, (4,), device=dev))
        opt.zero_grad()
        loss.backward()
        opt.step()
        check(bool(torch.isfinite(loss)), f"{group} {'learnable' if learn else 'fixed'}: training step", f"loss {float(loss):.3f}")


def test_compiled(check):
    print("5. compiled core = eager core")
    if not CUDA:
        print("  (skipped: no CUDA)")
        return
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
    check(rel(outs[1], outs[0]) < 1e-4, "output", f"{rel(outs[1], outs[0]):.1e}")
    check(rel(grads[1], grads[0]) < 1e-3, "gradients", f"{rel(grads[1], grads[0]):.1e}")


if __name__ == "__main__":
    check = Checker()
    test_position_bias(check)
    test_reference(check)
    test_block(check)
    test_network(check)
    test_compiled(check)
    print("ALL PASS" if check.ok else "SOME FAILED")
    sys.exit(0 if check.ok else 1)
