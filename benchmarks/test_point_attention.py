"""Steerable point attention (escnn2.pointconv.PointAttention).

    cd benchmarks
    python test_point_attention.py

1. edge_messages (per-edge messages through one sparse matrix) equals the per-edge filters of
   the convolution applied to the source features
2. the attention layer equals a direct reference: per-edge filters for keys and values, the
   query convolution, per-head dot products, a softmax over each node's incoming edges; with
   heads of equal width (views) and of unequal width (the scatter fallback)
3. equivariance: fixed layers and learnable layers at the uniform start are exactly equivariant
   (O(3), SO(3), O(2)), and their attention weights are invariant
4. with a non-uniform learnt likelihood the layer is not equivariant (the relaxation works)
5. query, key and value share one irrep map (one degree of equivariance per layer); gradients
   reach it and all three kernels
6. bipartite edges (out_coords) and an output node without incoming edges (gets the bias)
"""

import sys

import numpy as np
import torch
from scipy.spatial.transform import Rotation

import common  # noqa: F401  (sets up sys.path)
from escnn.nn import FieldType, GeometricTensor
import escnn2.kernels.irreps_mapping as im_mod
from escnn2 import gspaces as g2
from escnn2.kernels.irreps_mapping import IrrepsMapFourierBLact, _RECOMPUTE_FT
from escnn2.pointconv import R2PointAttention, R3PointAttention
from escnn2.pointconv.factorised import edge_messages

torch.manual_seed(0)
_LID = [52000]


def lid():
    _LID[0] += 10
    return _LID[0]


class Checker:
    def __init__(self):
        self.ok = True

    def __call__(self, cond, label, detail=""):
        print(f"  [{'PASS' if cond else 'FAIL'}] {label}{': ' + detail if detail else ''}")
        self.ok &= bool(cond)


def types(gs, dim3=True):
    G = gs.fibergroup
    if dim3:
        vec = gs.basespace_action
        in_t = FieldType(gs, [gs.trivial_repr, vec])
        out_t = FieldType(gs, [gs.trivial_repr, vec] * 2)
    else:
        in_t = FieldType(gs, [gs.trivial_repr, gs.irrep(1, 1)])
        out_t = FieldType(gs, [gs.trivial_repr, gs.irrep(1, 1)] * 2)
    return in_t, out_t


def graph(n, d, r=1.3):
    pos = torch.randn(n, d) * 0.6
    ei = torch.nonzero(torch.cdist(pos, pos) < r).T.contiguous()
    return pos, ei


def make(cls, in_t, out_t, learn, heads=2):
    return cls(in_t, out_t, heads=heads, width=1.0, n_rings=3, frequencies_cutoff=2.0,
               learnable_eq=learn, layer_id=lid(), L=2, L_out=4)


def maps_of(layer):
    return list(dict.fromkeys(m for m in layer.modules() if isinstance(m, IrrepsMapFourierBLact)))


def randomise(layer, scale=0.15):
    with torch.no_grad():
        for m in maps_of(layer):
            leaf = m._leaf()
            leaf.add_(scale * torch.randn_like(leaf))
            _RECOMPUTE_FT[m] = True


def element(gs, dim3, rng):
    G = gs.fibergroup
    if dim3:
        rv = Rotation.random(random_state=int(rng.integers(1 << 30))).as_rotvec()
        if G.name.startswith("O"):
            return G.element((int(rng.integers(2)), rv), param="EV")
        return G.element(rv, param="EV")
    return G.element((int(rng.integers(2)), float(rng.uniform(0, 2 * np.pi))))


def transformed(layer, gs, g, pos, x, ei):
    in_t, out_t = layer.in_type, layer.out_type
    M = torch.as_tensor(gs.basespace_action(g), dtype=pos.dtype)
    y = layer(GeometricTensor(x, in_t, pos), ei)
    a = layer.last_attention.clone()
    xg = x @ torch.as_tensor(in_t.representation(g), dtype=x.dtype).T
    yg = layer(GeometricTensor(xg, in_t, pos @ M.T), ei)
    ag = layer.last_attention.clone()
    ref = y.tensor @ torch.as_tensor(out_t.representation(g), dtype=x.dtype).T
    return float((yg.tensor - ref).abs().max() / ref.abs().max()), float((ag - a).abs().max())


def reference(layer, x, pos, ei):
    """Direct computation with per-edge filters."""
    src, dst = ei
    delta = pos[src] - pos[dst]
    xt = GeometricTensor(x, layer.in_type, pos)
    q = layer.query(xt, ei, edge_delta=delta).tensor
    k = torch.einsum("eoi,ei->eo", layer.key.expand_filter(delta), x[src])
    v = torch.einsum("eoi,ei->eo", layer.value.expand_filter(delta), x[src])
    heads = layer.heads
    out = torch.zeros(pos.shape[0], v.shape[1])
    for i in range(pos.shape[0]):
        e = (dst == i).nonzero().flatten()
        if len(e) == 0:
            continue
        for h in range(heads):
            kc = (layer.head_of_k == h).nonzero().flatten()
            vc = (layer.head_of_v == h).nonzero().flatten()
            logit = (q[i, kc][None] * k[e][:, kc]).sum(1) / np.sqrt(len(kc))
            a = torch.softmax(logit, 0)
            out[i, vc] = (a[:, None] * v[e][:, vc]).sum(0)
    b = layer.value.expand_bias()
    return out + (b if b is not None else 0)


def run(chk, name, gs, dim3):
    print(f"--- {name}")
    cls = R3PointAttention if dim3 else R2PointAttention
    in_t, out_t = types(gs, dim3)
    rng = np.random.default_rng(0)
    pos, ei = graph(40, 3 if dim3 else 2)
    x = torch.randn(40, in_t.size)

    layer = make(cls, in_t, out_t, learn=True)
    randomise(layer)
    src = ei[0]
    delta = pos[src] - pos[ei[1]]
    for conv, nm in ((layer.key, "key"), (layer.value, "value")):
        fac = edge_messages(x, conv.basissampler.compute_harmonics(delta), conv.expand_probe_filter(), src)
        ref = torch.einsum("eoi,ei->eo", conv.expand_filter(delta), x[src])
        err = float((fac - ref).abs().max() / ref.abs().max())
        chk(err < 1e-5, f"1. edge_messages = per-edge filters ({nm})", f"{err:.1e}")
    y = layer(GeometricTensor(x, in_t, pos), ei).tensor
    ref = reference(layer, x, pos, ei)
    err = float((y - ref).abs().max() / ref.abs().max())
    chk(err < 1e-5, "2. attention = direct reference", f"{err:.1e}")
    vec = [gs.basespace_action] if dim3 else [gs.irrep(1, 1)]
    uneven = FieldType(gs, [gs.trivial_repr] + vec * 3)            # heads of unequal width
    layer_u = make(cls, in_t, uneven, learn=True)
    randomise(layer_u)
    assert not layer_u.dk and not layer_u.dv
    y = layer_u(GeometricTensor(x, in_t, pos), ei).tensor
    ref = reference(layer_u, x, pos, ei)
    err = float((y - ref).abs().max() / ref.abs().max())
    chk(err < 1e-5, "2. attention = direct reference, heads of unequal width", f"{err:.1e}")

    for learn in (False, True):
        layer = make(cls, in_t, out_t, learn=learn)
        errs = [transformed(layer, gs, element(gs, dim3, rng), pos, x, ei) for _ in range(3)]
        e_out, e_att = max(e for e, _ in errs), max(a for _, a in errs)
        chk(e_out < 1e-4 and e_att < 1e-5, f"3. {'learnable (uniform start)' if learn else 'fixed'}: equivariant, invariant attention",
            f"output {e_out:.1e}, attention {e_att:.1e}")
    layer = make(cls, in_t, out_t, learn=True)
    randomise(layer, 0.3)
    errs = [transformed(layer, gs, element(gs, dim3, rng), pos, x, ei) for _ in range(3)]
    chk(min(e for e, _ in errs) > 1e-3, "4. non-uniform likelihood: not equivariant",
        f"min output error {min(e for e, _ in errs):.1e}, attention change up to {max(a for _, a in errs):.1e}")

    layer = make(cls, in_t, out_t, learn=True)
    maps = maps_of(layer)
    shared = all(any(m is mm for mm in maps_of(c)) for c in (layer.query, layer.key, layer.value) for m in maps_of(c)) \
        and len({id(m) for m in maps}) == len({m.layer_id for m in maps})
    chk(shared and {m.layer_id for m in maps} == {layer.layer_id}, "5. query, key, value share the layer's likelihood",
        f"{len(maps)} irrep map(s), layer ids {sorted({m.layer_id for m in maps})}")
    randomise(layer)
    layer(GeometricTensor(x, in_t, pos), ei).tensor.square().sum().backward()
    g_lik = all(m._leaf().grad is not None and float(m._leaf().grad.abs().max()) > 0 for m in maps)
    g_w = all(c.weights.grad is not None and float(c.weights.grad.abs().max()) > 0 for c in (layer.query, layer.key, layer.value))
    chk(g_lik and g_w, "5. gradients reach the likelihood and all three kernels")

    pos_c = pos[:7].clone()
    pos_c[6] += 50.0                                       # far away: no incoming edges
    ei_b = torch.nonzero(torch.cdist(pos, pos_c) < 1.3).T.contiguous()
    layer = make(cls, in_t, out_t, learn=True)
    randomise(layer)
    yb = layer(GeometricTensor(x, in_t, pos), ei_b, out_coords=pos_c).tensor
    b = layer.value.expand_bias()
    chk(yb.shape == (7, out_t.size) and torch.allclose(yb[6], b if b is not None else torch.zeros(out_t.size)),
        "6. bipartite edges; a node without incoming edges gets the bias")


if __name__ == "__main__":
    chk = Checker()
    run(chk, "O(3)", g2.flipRot3dOnR3(), True)
    run(chk, "SO(3)", g2.rot3dOnR3(), True)
    run(chk, "O(2)", g2.flipRot2dOnR2(-1), False)
    print("ALL PASS" if chk.ok else "SOME FAILED")
    sys.exit(0 if chk.ok else 1)
