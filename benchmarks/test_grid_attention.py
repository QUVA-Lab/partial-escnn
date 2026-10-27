"""Steerable local self-attention on grids (escnn2.grid_attention).

    cd benchmarks
    python test_grid_attention.py

1. the 2D layer equals a direct per-pixel reference (unfolded windows, per-head softmax), with
   heads of equal width (views over all offsets) and of unequal width (the fallback); windows 3 and 5;
   both forms (keys and values per offset, or the filters contracted with query and weighted inputs),
   which also give the same gradients
2. equivariance under the grid's symmetries (90-degree rotations, mirrors / the inversion):
   exact for fixed layers and for learnable ones at the uniform start; 2D O(2), SO(2), 3D O(3), SO(3)
3. a non-uniform learnt likelihood breaks it (the relaxation works)
4. query, key and value share one likelihood; gradients reach it and all three filters
5. checkpoint=True gives the same output and gradients
6. networks_grid.SteerableGridNet (2D O(2), 3D O(3); convolution and attention; fixed and learnable
   at the uniform start): invariant features before the head do not change under a 90-degree rotation
   of the input (relative to their change between two inputs; sizes where the stride-2 pooling maps
   the grid onto itself under rotation), and a training step runs
"""

import sys

import numpy as np
import torch
import torch.nn.functional as F

import common  # noqa: F401  (sets up sys.path)
from escnn.nn import FieldType, GeometricTensor
from escnn2 import gspaces as g2
from escnn2.grid_attention import R2Attention, R3Attention
from escnn2.kernels.irreps_mapping import IrrepsMapFourierBLact, _RECOMPUTE_FT

torch.manual_seed(0)
_LID = [54000]


def lid():
    _LID[0] += 10
    return _LID[0]


class Checker:
    def __init__(self):
        self.ok = True

    def __call__(self, cond, label, detail=""):
        print(f"  [{'PASS' if cond else 'FAIL'}] {label}{': ' + detail if detail else ''}")
        self.ok &= bool(cond)


def maps_of(layer):
    return list(dict.fromkeys(m for m in layer.modules() if isinstance(m, IrrepsMapFourierBLact)))


def randomise(layer, scale=0.2):
    with torch.no_grad():
        for m in maps_of(layer):
            leaf = m._leaf()
            leaf.add_(scale * torch.randn_like(leaf))
            _RECOMPUTE_FT[m] = True


def make(cls, in_t, out_t, learn, heads=2, checkpoint=False, kernel_size=3, form="auto"):
    return cls(in_t, out_t, kernel_size=kernel_size, heads=heads, checkpoint=checkpoint, form=form,
               learnable_eq=learn, layer_id=lid(), L=2, L_out=4)


def eq_error(layer, x, g):
    y = layer(x)
    yg = layer(x.transform(g))
    ref = y.transform(g)
    return float((yg.tensor - ref.tensor).abs().max() / ref.tensor.abs().max())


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
        logit = (q[:, kc, None] * kk[:, kc]).sum(1) / np.sqrt(len(kc))
        a = torch.softmax(logit, 1)
        out[:, vc] = (a[:, None] * vv[:, vc]).sum(2)
    return out + (b.view(1, -1, 1, 1) if b is not None else 0)


def run(chk, name, gs, dim, elements):
    print(f"--- {name}")
    cls = R2Attention if dim == 2 else R3Attention
    G = gs.fibergroup
    vec = [gs.irrep(1, 1)] if name == "O(2)" else ([gs.irrep(1)] if name == "SO(2)" else [gs.basespace_action])
    in_t = FieldType(gs, [gs.trivial_repr] + vec)
    out_t = FieldType(gs, ([gs.trivial_repr] + vec) * 2)
    size = (9,) * dim
    x = GeometricTensor(torch.randn((2, in_t.size) + size), in_t)

    if dim == 2:
        for ks in (3, 5):
            for form in ("keys", "input"):
                layer = make(cls, in_t, out_t, True, kernel_size=ks, form=form)
                randomise(layer)
                err = float((layer(x).tensor - reference_2d(layer, x)).abs().max() / reference_2d(layer, x).abs().max())
                chk(err < 1e-5, f"1. equals the direct per-pixel reference (window {ks}, form {form})", f"{err:.1e}")
                if ks == 3:
                    layer.zero_grad()
                    layer(x).tensor.square().sum().backward()
                    grads = {nm: p.grad.clone() for nm, p in layer.named_parameters() if p.grad is not None}
                    if form == "keys":
                        ref_grads, ref_layer = grads, layer
                    else:   # same parameters in both forms: copy the "keys" layer's and compare gradients
                        layer.load_state_dict(ref_layer.state_dict())
                        for m in maps_of(layer):
                            _RECOMPUTE_FT[m] = True
                        layer.zero_grad()
                        layer(x).tensor.square().sum().backward()
                        err = max(float((p.grad - ref_grads[nm]).abs().max() / ref_grads[nm].abs().max().clamp(min=1e-12))
                                  for nm, p in layer.named_parameters() if p.grad is not None)
                        chk(err < 1e-4, "1. form input: same gradients as form keys", f"{err:.1e}")
        uneven = FieldType(gs, [gs.trivial_repr] + vec * 3)          # heads of 1 + 2 and 2 + 2 channels
        layer = make(cls, in_t, uneven, True, form="input")       # unequal widths: always the fallback
        randomise(layer)
        assert not layer.dk and not layer.dv
        err = float((layer(x).tensor - reference_2d(layer, x)).abs().max() / reference_2d(layer, x).abs().max())
        chk(err < 1e-5, "1. equals the reference with heads of unequal width", f"{err:.1e}")

    for learn in (False, True):
        layer = make(cls, in_t, out_t, learn)
        layer.eval()
        e = max(eq_error(layer, x, G.element(*el)) for el in elements)
        chk(e < 1e-4, f"2. {'learnable (uniform start)' if learn else 'fixed'}: equivariant under the grid symmetries", f"{e:.1e}")

    layer = make(cls, in_t, out_t, True)
    randomise(layer, 0.4)
    layer.eval()
    e = min(eq_error(layer, x, G.element(*el)) for el in elements)
    chk(e > 1e-3, "3. non-uniform likelihood: not equivariant", f"min error {e:.1e}")

    layer = make(cls, in_t, out_t, True)
    maps = maps_of(layer)
    chk({m.layer_id for m in maps} == {layer.layer_id}, "4. one likelihood for query, key and value",
        f"{len(maps)} map(s)")
    randomise(layer)
    layer(x).tensor.square().sum().backward()
    ok = all(m._leaf().grad is not None and float(m._leaf().grad.abs().max()) > 0 for m in maps) and \
        all(c.weights.grad is not None and float(c.weights.grad.abs().max()) > 0 for c in (layer.query, layer.key, layer.value))
    chk(ok, "4. gradients reach the likelihood and all three filters")

    layer_c = make(cls, in_t, out_t, True, checkpoint=True)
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
    same = float((y1 - y2).abs().max()) < 1e-6 and g1.shape == g2_.shape and \
        float((g1 - g2_).abs().max() / g1.abs().max()) < 1e-5
    chk(same, "5. checkpoint: same output and gradients")


def run_networks(chk):
    print("--- networks (SteerableGridNet)")
    from networks.networks_grid import SteerableGridNet
    q = np.pi / 2
    for dim, group, size, el in ((2, "O2", 25, ((0, q),)), (3, "O3", 13, ((0, q * np.array([0, 0, 1.0])), "EV"))):
        for layer in ("conv", "attention"):
            for learn in (False, True):
                net = SteerableGridNet(dim=dim, group=group, n_classes=5, channels=2, stages=3, layer=layer, heads=2,
                                       learn_eq=learn, iteration=lid())
                # invariant features before the head, batch-norm in training mode (batch statistics:
                # at initialisation the eval-mode statistics damp the signal so much that a comparison of
                # logits is uninformative); rotation error relative to the change between two inputs
                feats = lambda inp: net.final(net.blocks(GeometricTensor(inp, net.in_type))).tensor.flatten(2).mean(-1)  # noqa: E731
                x = torch.randn((3, 1) + (size,) * dim)
                x2 = torch.randn((3, 1) + (size,) * dim)
                g = net.gspace.fibergroup.element(*el)
                xg = GeometricTensor(x, net.in_type).transform(g).tensor
                with torch.no_grad():
                    f, fg, f2 = feats(x), feats(xg), feats(x2)
                err = float((f - fg).abs().max() / (f - f2).abs().max())
                net.train()
                loss = net(torch.randn((4, 1) + (size,) * dim)).square().mean()
                loss.backward()
                n = sum(p.numel() for p in net.parameters())
                chk(err < 1e-4, f"6. {dim}D {layer:9s} {'learnable' if learn else 'fixed':9s}: invariant features, training step",
                    f"rotation / input change {err:.1e}, {n} parameters")


if __name__ == "__main__":
    chk = Checker()
    q = np.pi / 2
    run(chk, "O(2)", g2.flipRot2dOnR2(-1), 2, [((0, q),), ((0, 2 * q),), ((1, 0.0),), ((1, q),)])
    run(chk, "SO(2)", g2.rot2dOnR2(-1), 2, [(q,), (2 * q,)])
    z, x_ = np.array([0, 0, 1.0]), np.array([1.0, 0, 0])
    run(chk, "O(3)", g2.flipRot3dOnR3(), 3, [((0, q * z), "EV"), ((0, q * x_), "EV"), ((1, np.zeros(3)), "EV")])
    run(chk, "SO(3)", g2.rot3dOnR3(), 3, [(q * z, "EV"), (q * x_, "EV")])
    run_networks(chk)
    print("ALL PASS" if chk.ok else "SOME FAILED")
    sys.exit(0 if chk.ok else 1)
