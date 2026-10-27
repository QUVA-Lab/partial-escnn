"""Equiformer-style blocks (escnn2.pointconv.equiformer) and MLP attention.

    cd benchmarks
    python test_equiformer.py

1. EquivariantLayerNorm: equivariant; every irrep group has RMS = its scale (1 at init), scalars
   are centred
2. MLP attention (PointAttention attention="mlp"): exactly equivariant with invariant attention
   weights for fixed layers and learnable ones at the uniform start; a non-uniform likelihood breaks it
2b. depthwise kernels (DepthwisePointKernel): equal a direct per-edge, per-field computation;
   depthwise attention is equivariant at the uniform start and has fewer kernel weights
3. EquiformerBlock (depthwise): the same; all its steerable layers share one likelihood; gradients
   reach the likelihood, the depthwise kernels, the linear maps, the feed-forward and the layer norms
4. SteerablePointNet(layer="equiformer") (O(3)): invariant features before the head under random
   O(3) elements (relative to their change between two clouds; neighbour truncation off, so the
   graph is rotation invariant on the CPU), and a training step runs
"""

import sys

import numpy as np
import torch
from scipy.spatial.transform import Rotation

import common  # noqa: F401  (sets up sys.path)
from escnn.group import directsum
from escnn.nn import FieldType, GeometricTensor
from escnn2 import gspaces as g2
from escnn2.kernels.irreps_mapping import IrrepsMapFourierBLact, _RECOMPUTE_FT
from escnn2.pointconv import EquiformerBlock, EquivariantLayerNorm, R3PointAttention, R3PointConv
from escnn2.pointconv.point_attention import DepthwisePointKernel

torch.manual_seed(0)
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


def maps_of(m):
    return list(dict.fromkeys(x for x in m.modules() if isinstance(x, IrrepsMapFourierBLact)))


def randomise(m, scale=0.2):
    with torch.no_grad():
        for im in maps_of(m):
            leaf = im._leaf()
            leaf.add_(scale * torch.randn_like(leaf))
            _RECOMPUTE_FT[im] = True


def element(G, rng):
    rv = Rotation.random(random_state=int(rng.integers(1 << 30))).as_rotvec()
    return G.element((int(rng.integers(2)), rv), param="EV")


def block_type(gs, c=4):
    G = gs.fibergroup
    field = directsum([G.irrep(0, 0), G.irrep(1, 1), G.irrep(1, 0)])
    return FieldType(gs, [field] * c)


def eq_error(layer, gs, g, x, pos, ei, call):
    in_t, out_t = layer.in_type, layer.out_type
    M = torch.as_tensor(gs.basespace_action(g), dtype=pos.dtype)
    y = call(layer, GeometricTensor(x, in_t, pos), ei, pos)
    xg = x @ torch.as_tensor(in_t.representation(g), dtype=x.dtype).T
    yg = call(layer, GeometricTensor(xg, in_t, pos @ M.T), ei, pos @ M.T)
    ref = y @ torch.as_tensor(out_t.representation(g), dtype=x.dtype).T
    return float((yg - ref).abs().max() / ref.abs().max())


def main():
    chk = Checker()
    gs = g2.flipRot3dOnR3()
    G = gs.fibergroup
    rng = np.random.default_rng(0)
    t = block_type(gs)
    pos = torch.randn(40, 3) * 0.6
    ei = torch.nonzero(torch.cdist(pos, pos) < 1.3).T.contiguous()
    x = torch.randn(40, t.size)

    print("1. layer norm")
    ln = EquivariantLayerNorm(t)
    e = max(eq_error(ln, gs, element(G, rng), x, pos, ei, lambda m, xx, _e, _p: m(xx).tensor) for _ in range(3))
    y = ln(GeometricTensor(x, t, pos)).tensor
    ok = True
    for j in range(len(ln.irrep_ids)):
        idx = getattr(ln, f"idx_{j}")
        X = y[:, idx]
        if ln.trivial[j]:
            ok &= float(X.mean(1).abs().max()) < 1e-5
        ok &= float((X.pow(2).mean((1, 2)) - 1).abs().max()) < 1e-3
    chk(e < 1e-5 and ok, "equivariant; unit RMS per irrep group, centred scalars", f"error {e:.1e}")

    print("2. MLP attention")
    call_a = lambda m, xx, ee, _p: m(xx, ee).tensor  # noqa: E731
    for learn in (False, True):
        a = R3PointAttention(t, t, heads=2, attention="mlp", learnable_eq=learn, layer_id=lid(), L=2, L_out=4,
                             width=1.0, n_rings=3, frequencies_cutoff=2.0)
        errs = []
        for _ in range(3):
            g = element(G, rng)
            errs.append(eq_error(a, gs, g, x, pos, ei, call_a))
        att_y = a.last_attention.clone()
        a(GeometricTensor(x, t, pos), ei)
        chk(max(errs) < 1e-4, f"{'learnable (uniform start)' if learn else 'fixed'}: equivariant", f"{max(errs):.1e}")
    a = R3PointAttention(t, t, heads=2, attention="mlp", learnable_eq=True, layer_id=lid(), L=2, L_out=4,
                         width=1.0, n_rings=3, frequencies_cutoff=2.0)
    M = torch.as_tensor(gs.basespace_action(element(G, rng)), dtype=pos.dtype)
    a(GeometricTensor(x, t, pos), ei)
    a0 = a.last_attention.clone()
    g = element(G, rng)
    xg = x @ torch.as_tensor(t.representation(g), dtype=x.dtype).T
    a(GeometricTensor(xg, t, pos @ torch.as_tensor(gs.basespace_action(g), dtype=pos.dtype).T), ei)
    chk(float((a.last_attention - a0).abs().max()) < 1e-5, "attention weights invariant at the uniform start",
        f"{float((a.last_attention - a0).abs().max()):.1e}")
    randomise(a, 0.3)
    e = min(eq_error(a, gs, element(G, rng), x, pos, ei, call_a) for _ in range(3))
    chk(e > 1e-3, "non-uniform likelihood: not equivariant", f"min error {e:.1e}")

    print("2b. depthwise kernels")
    dw = DepthwisePointKernel(R3PointConv, t, learnable_eq=True, layer_id=lid(), L=2, L_out=4, width=1.0, n_rings=3,
                              frequencies_cutoff=2.0)
    randomise(dw)
    src = ei[0]
    delta = pos[src] - pos[ei[1]]
    fac = dw.edge_messages(x, delta, src)
    Y = dw.template.basissampler.compute_harmonics(delta)
    D = dw.filters()
    d = dw.d
    ref = torch.cat([torch.einsum("eh,hoi,ei->eo", Y, D[c], x[src][:, c * d:(c + 1) * d]) for c in range(dw.fields)], 1)
    err = float((fac - ref).abs().max() / ref.abs().max())
    chk(err < 1e-5, "equal the direct per-edge, per-field computation", f"{err:.1e}")
    loop = torch.stack([dw.template.basissampler.expand_on_probe(dw.weights[c]) for c in range(dw.fields)])
    err = float((D - loop).abs().max() / loop.abs().max())
    chk(err < 1e-5, "batched filters = per-field expand_on_probe", f"{err:.1e}")
    for learn in (False, True):
        a = R3PointAttention(t, t, heads=2, attention="mlp", depthwise=True, learnable_eq=learn, layer_id=lid(), L=2,
                             L_out=4, width=1.0, n_rings=3, frequencies_cutoff=2.0)
        e = max(eq_error(a, gs, element(G, rng), x, pos, ei, call_a) for _ in range(3))
        chk(e < 1e-4, f"depthwise attention, {'learnable (uniform start)' if learn else 'fixed'}: equivariant", f"{e:.1e}")
    full = R3PointAttention(t, t, heads=2, attention="mlp", learnable_eq=True, layer_id=lid(), L=2, L_out=4,
                            width=1.0, n_rings=3, frequencies_cutoff=2.0)
    n_full = sum(c.weights.numel() for c in (full.query, full.key, full.value))
    n_dw = sum(k.weights.numel() for k in (a.dw_query, a.dw_key, a.dw_value)) + \
        sum(p.numel() for m in (a.mix_query, a.mix_key, a.mix_value) for p in m.parameters())
    chk(n_dw < n_full, "fewer kernel weights than full kernels (learnable)", f"{n_dw} vs {n_full}")

    print("3. Equiformer block")
    call_b = lambda m, xx, ee, p: m(xx, ee, edge_delta=p[ee[0]] - p[ee[1]]).tensor  # noqa: E731
    for learn in (False, True):
        b = EquiformerBlock(t, heads=2, learnable_eq=learn, layer_id=lid(), L=2, L_out=4, width=1.0, n_rings=3,
                            frequencies_cutoff=2.0)
        e = max(eq_error(b, gs, element(G, rng), x, pos, ei, call_b) for _ in range(3))
        chk(e < 1e-4, f"{'learnable (uniform start)' if learn else 'fixed'}: equivariant", f"{e:.1e}")
    b = EquiformerBlock(t, heads=2, learnable_eq=True, layer_id=lid(), L=2, L_out=4, width=1.0, n_rings=3,
                        frequencies_cutoff=2.0)
    maps = maps_of(b)
    chk({m.layer_id for m in maps} == {b.layer_id}, "one likelihood for attention and feed-forward",
        f"{len(maps)} irrep map(s) with layer id(s) {sorted({m.layer_id for m in maps})}")
    randomise(b, 0.3)
    e = min(eq_error(b, gs, element(G, rng), x, pos, ei, call_b) for _ in range(3))
    chk(e > 1e-3, "non-uniform likelihood: not equivariant", f"min error {e:.1e}")
    for p in b.parameters():
        p.grad = None
    call_b(b, GeometricTensor(x, t, pos), ei, pos).square().sum().backward()
    parts = {"likelihood": [m._leaf() for m in maps], "depthwise kernels": [b.attn.dw_key.weights, b.attn.dw_value.weights,
             b.attn.dw_query.weights, b.attn.attn_weight], "linear maps": [p for m in (b.attn.mix_key, b.attn.mix_value,
             b.attn.mix_query) for p in m.parameters()], "feed-forward": [p for p in b.ffn1.parameters()] +
             [p for p in b.ffn2.parameters()], "layer norms": list(b.norm1.parameters()) + list(b.norm2.parameters())}
    ok = {k: all(p.grad is not None and float(p.grad.abs().max()) > 0 for p in v if p.requires_grad) for k, v in parts.items()}
    chk(all(ok.values()), "gradients reach every part", str(ok))

    print("4. network")
    from networks.networks_point import SteerablePointNet
    for learn in (False, True):
        net = SteerablePointNet(group="O3", n_classes=5, channels=4, levels=((0.5, 0.6), (0.5, 1.2)), learn_eq=learn,
                                L_in=2, L_out=4, iteration=lid(), layer="equiformer", heads=2, blocks=1,
                                max_num_neighbors=4096)
        enc = net.encoder

        def feats(p, n, b):
            xx = enc.input_tensor(p, b, n)
            h, pp, bb = enc.encode(xx, p, b)[-1]
            from escnn2.pointconv.graph_utils import radius_edges
            e2 = radius_edges(pp, bb, pp, bb, net.final_radius, enc.max_num_neighbors)
            h = net.final_conv(h, e2, edge_delta=(pp[e2[0]] - pp[e2[1]]) / net.final_radius).tensor
            return torch.zeros(2, h.shape[1]).index_add_(0, bb, h)

        p1 = torch.randn(2 * 64, 3) * 0.5
        n1 = torch.nn.functional.normalize(torch.randn(2 * 64, 3), dim=1)
        p2 = torch.randn(2 * 64, 3) * 0.5
        bt = torch.arange(2).repeat_interleave(64)
        g = element(G, rng)
        Mg = torch.as_tensor(gs.basespace_action(g), dtype=torch.float32)
        with torch.no_grad():
            f1, f2 = feats(p1, n1, bt), feats(p2, n1, bt)
            fg = feats(p1 @ Mg.T, n1 @ Mg.T, bt)
        err = float((f1 - fg).abs().max() / (f1 - f2).abs().max())
        loss = net(p1, n1, bt, n_clouds=2).square().mean()
        loss.backward()
        n_par = sum(p.numel() for p in net.parameters())
        chk(err < 1e-4, f"{'learnable' if learn else 'fixed'}: invariant features, training step",
            f"rotation / input change {err:.1e}, {n_par} parameters")
    print("ALL PASS" if chk.ok else "SOME FAILED")
    return chk.ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
