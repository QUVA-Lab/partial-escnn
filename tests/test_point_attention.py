"""Steerable point attention (escnn2.pointconv.R2PointAttention / R3PointAttention).
Port of benchmarks/test_point_attention.py.

1. edge_messages equals the per-edge filters of the convolution applied to the source features
2. the layer equals a direct reference (per-edge filters, per-head softmax over incoming edges);
   heads of equal width (views) and of unequal width (the scatter fallback)
3. fixed layers and learnable ones at the uniform start are equivariant, attention weights invariant
4. a non-uniform likelihood breaks equivariance
5. query, key and value share one irrep map; gradients reach it and all three kernels
6. bipartite edges (out_coords); an output node without incoming edges gets the bias
"""

import numpy as np
import pytest
import torch
from escnn.nn import FieldType, GeometricTensor

from escnn2 import gspaces as g2
from escnn2.pointconv import R2PointAttention, R3PointAttention
from escnn2.pointconv.factorised import edge_messages
from _helpers import grad_nonzero, maps_of, o3_element, radius_graph, randomise, rel

GROUPS = {"O3": (g2.flipRot3dOnR3, True), "SO3": (g2.rot3dOnR3, True), "O2": (lambda: g2.flipRot2dOnR2(-1), False)}


@pytest.fixture(params=list(GROUPS))
def setup(request):
    mk, dim3 = GROUPS[request.param]
    gs = mk()
    if dim3:
        vec = [gs.basespace_action]
    else:
        vec = [gs.irrep(1, 1)]
    in_t = FieldType(gs, [gs.trivial_repr] + vec)
    out_t = FieldType(gs, ([gs.trivial_repr] + vec) * 2)
    pos = torch.randn(40, 3 if dim3 else 2) * 0.6
    x = torch.randn(40, in_t.size)
    cls = R3PointAttention if dim3 else R2PointAttention
    return dict(gs=gs, dim3=dim3, vec=vec, in_t=in_t, out_t=out_t, pos=pos, ei=radius_graph(pos, 1.3), x=x, cls=cls)


def make(s, learn, out_t=None, heads=2, lid=None):
    return s["cls"](s["in_t"], out_t or s["out_t"], heads=heads, width=1.0, n_rings=3, frequencies_cutoff=2.0,
                    learnable_eq=learn, layer_id=lid(), L=2, L_out=4)


def element(s, rng):
    G = s["gs"].fibergroup
    if s["dim3"]:
        return o3_element(G, rng)
    return G.element((int(rng.integers(2)), float(rng.uniform(0, 2 * np.pi))))


def transformed(layer, gs, g, pos, x, ei):
    """(output equivariance error, max change of the attention weights)"""
    in_t, out_t = layer.in_type, layer.out_type
    M = torch.as_tensor(gs.basespace_action(g), dtype=pos.dtype)
    y = layer(GeometricTensor(x, in_t, pos), ei)
    a = layer.last_attention.clone()
    xg = x @ torch.as_tensor(in_t.representation(g), dtype=x.dtype).T
    yg = layer(GeometricTensor(xg, in_t, pos @ M.T), ei)
    ref = y.tensor @ torch.as_tensor(out_t.representation(g), dtype=x.dtype).T
    return float((yg.tensor - ref).abs().max() / ref.abs().max()), float((layer.last_attention - a).abs().max())


def reference(layer, x, pos, ei):
    """Direct computation with per-edge filters."""
    src, dst = ei
    delta = pos[src] - pos[dst]
    q = layer.query(GeometricTensor(x, layer.in_type, pos), ei, edge_delta=delta).tensor
    k = torch.einsum("eoi,ei->eo", layer.key.expand_filter(delta), x[src])
    v = torch.einsum("eoi,ei->eo", layer.value.expand_filter(delta), x[src])
    out = torch.zeros(pos.shape[0], v.shape[1])
    for i in range(pos.shape[0]):
        e = (dst == i).nonzero().flatten()
        if len(e) == 0:
            continue
        for h in range(layer.heads):
            kc = (layer.head_of_k == h).nonzero().flatten()
            vc = (layer.head_of_v == h).nonzero().flatten()
            a = torch.softmax((q[i, kc][None] * k[e][:, kc]).sum(1) / np.sqrt(len(kc)), 0)
            out[i, vc] = (a[:, None] * v[e][:, vc]).sum(0)
    b = layer.value.expand_bias()
    return out + (b if b is not None else 0)


def test_edge_messages(setup, lid):
    s = setup
    layer = make(s, True, lid=lid)
    randomise(layer, 0.15)
    src = s["ei"][0]
    delta = s["pos"][src] - s["pos"][s["ei"][1]]
    for conv in (layer.key, layer.value):
        got = edge_messages(s["x"], conv.basissampler.compute_harmonics(delta), conv.expand_probe_filter(), src)
        assert rel(got, torch.einsum("eoi,ei->eo", conv.expand_filter(delta), s["x"][src])) < 1e-5


@pytest.mark.parametrize("uneven", [False, True], ids=["equal-heads", "unequal-heads"])
def test_equals_reference(setup, uneven, lid):
    s = setup
    out_t = FieldType(s["gs"], [s["gs"].trivial_repr] + s["vec"] * 3) if uneven else None
    layer = make(s, True, out_t, lid=lid)
    randomise(layer, 0.15)
    if uneven:
        assert not layer.dk and not layer.dv
    y = layer(GeometricTensor(s["x"], s["in_t"], s["pos"]), s["ei"]).tensor
    assert rel(y, reference(layer, s["x"], s["pos"], s["ei"])) < 1e-5


@pytest.mark.parametrize("learn", [False, True], ids=["fixed", "learnable-uniform"])
def test_equivariant_invariant_attention(setup, learn, lid):
    s = setup
    rng = np.random.default_rng(0)
    layer = make(s, learn, lid=lid)
    errs = [transformed(layer, s["gs"], element(s, rng), s["pos"], s["x"], s["ei"]) for _ in range(3)]
    assert max(e for e, _ in errs) < 1e-4, "output equivariant"
    assert max(a for _, a in errs) < 1e-5, "attention invariant"


def test_non_uniform_breaks(setup, lid):
    s = setup
    rng = np.random.default_rng(0)
    layer = make(s, True, lid=lid)
    randomise(layer, 0.3)
    errs = [transformed(layer, s["gs"], element(s, rng), s["pos"], s["x"], s["ei"]) for _ in range(3)]
    assert min(e for e, _ in errs) > 1e-3


def test_shared_likelihood_and_gradients(setup, lid):
    s = setup
    layer = make(s, True, lid=lid)
    maps = maps_of(layer)
    assert all(any(m is mm for mm in maps) for c in (layer.query, layer.key, layer.value) for m in maps_of(c))
    assert len(maps) == len({m.layer_id for m in maps}) and {m.layer_id for m in maps} == {layer.layer_id}
    randomise(layer, 0.15)
    layer(GeometricTensor(s["x"], s["in_t"], s["pos"]), s["ei"]).tensor.square().sum().backward()
    assert all(grad_nonzero(m._leaf()) for m in maps)
    assert all(grad_nonzero(c.weights) for c in (layer.query, layer.key, layer.value))


def test_bipartite_and_empty_node(setup, lid):
    s = setup
    pos = s["pos"]
    pos_c = pos[:7].clone()
    pos_c[6] += 50.0                                       # far away: no incoming edges
    ei_b = torch.nonzero(torch.cdist(pos, pos_c) < 1.3).T.contiguous()
    layer = make(s, True, lid=lid)
    randomise(layer, 0.15)
    yb = layer(GeometricTensor(s["x"], s["in_t"], pos), ei_b, out_coords=pos_c).tensor
    b = layer.value.expand_bias()
    assert yb.shape == (7, s["out_t"].size)
    assert torch.allclose(yb[6], b if b is not None else torch.zeros(s["out_t"].size))


def test_point_type_cache_survives_id_reuse(monkeypatch):
    """point_type caches the 0-dimensional gspace per gspace id; an id reused by a later gspace of another group
    (after the first was garbage-collected) must not return the stale entry (regression: SteerableViT('trivial')
    failed with escnn's FieldType assertion depending on test order)."""
    from escnn.gspaces import no_base_space
    import escnn2.pointconv.point_attention as pa
    gs, other = g2.rot2dOnR2(1), g2.flipRot2dOnR2(-1)
    monkeypatch.setitem(pa._POINT_GSPACES, id(gs), (other, no_base_space(other.fibergroup)))
    t = pa.point_type(FieldType(gs, [gs.trivial_repr] * 2))
    assert t.fibergroup == gs.fibergroup
