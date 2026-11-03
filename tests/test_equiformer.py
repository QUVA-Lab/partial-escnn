"""Equivariant layer norm, MLP attention, depthwise kernels and the Equiformer block on point clouds (O(3)).
Port of benchmarks/test_equiformer.py."""

import numpy as np
import pytest
import torch
from escnn.group import directsum
from escnn.nn import FieldType, GeometricTensor

from escnn2 import gspaces as g2
from escnn2.pointconv import EquiformerBlock, EquivariantLayerNorm, R3PointAttention, R3PointConv
from escnn2.pointconv.graph_utils import radius_edges
from escnn2.pointconv.point_attention import DepthwisePointKernel
from networks.networks_point import SteerablePointNet
from _helpers import maps_of, o3_element, point_equivariance_error, radius_graph, randomise

KW = dict(L=2, L_out=4, width=1.0, n_rings=3, frequencies_cutoff=2.0)


@pytest.fixture
def s():
    gs = g2.flipRot3dOnR3()
    G = gs.fibergroup
    t = FieldType(gs, [directsum([G.irrep(0, 0), G.irrep(1, 1), G.irrep(1, 0)])] * 4)
    pos = torch.randn(40, 3) * 0.6
    return dict(gs=gs, G=G, t=t, pos=pos, ei=radius_graph(pos, 1.3), x=torch.randn(40, t.size),
                rng=np.random.default_rng(0))


def eq_errors(layer, s, call, n=3):
    return [point_equivariance_error(layer, s["gs"], o3_element(s["G"], s["rng"]), s["pos"], s["x"], s["ei"], call)
            for _ in range(n)]


call_attention = lambda m, xx, ee, _p: m(xx, ee).tensor  # noqa: E731
call_block = lambda m, xx, ee, p: m(xx, ee, edge_delta=p[ee[0]] - p[ee[1]]).tensor  # noqa: E731


def test_layer_norm(s):
    ln = EquivariantLayerNorm(s["t"])
    assert max(eq_errors(ln, s, lambda m, xx, _e, _p: m(xx).tensor)) < 1e-5
    y = ln(GeometricTensor(s["x"], s["t"], s["pos"])).tensor
    for j in range(len(ln.irrep_ids)):
        X = y[:, getattr(ln, f"idx_{j}")]
        if ln.trivial[j]:
            assert float(X.mean(1).abs().max()) < 1e-5, "centred scalars"
        assert float((X.pow(2).mean((1, 2)) - 1).abs().max()) < 1e-3, "unit RMS per irrep group"


def attention(s, learn, lid, **kw):
    return R3PointAttention(s["t"], s["t"], heads=2, attention="mlp", learnable_eq=learn, layer_id=lid(), **KW, **kw)


@pytest.mark.parametrize("learn", [False, True], ids=["fixed", "learnable-uniform"])
def test_mlp_attention_equivariant(s, learn, lid):
    assert max(eq_errors(attention(s, learn, lid), s, call_attention)) < 1e-4


def test_mlp_attention_invariant_weights_then_broken(s, lid):
    a = attention(s, True, lid)
    t, pos, x = s["t"], s["pos"], s["x"]
    a(GeometricTensor(x, t, pos), s["ei"])
    a0 = a.last_attention.clone()
    g = o3_element(s["G"], s["rng"])
    xg = x @ torch.as_tensor(t.representation(g), dtype=x.dtype).T
    a(GeometricTensor(xg, t, pos @ torch.as_tensor(s["gs"].basespace_action(g), dtype=pos.dtype).T), s["ei"])
    assert float((a.last_attention - a0).abs().max()) < 1e-5, "attention weights invariant at the uniform start"
    randomise(a, 0.3)
    assert min(eq_errors(a, s, call_attention)) > 1e-3, "non-uniform likelihood: not equivariant"


def test_depthwise_kernels(s, lid):
    dw = DepthwisePointKernel(R3PointConv, s["t"], learnable_eq=True, layer_id=lid(), **KW)
    randomise(dw, 0.2)
    x, ei = s["x"], s["ei"]
    src = ei[0]
    delta = s["pos"][src] - s["pos"][ei[1]]
    got = dw.edge_messages(x, delta, src)
    Y = dw.template.basissampler.compute_harmonics(delta)
    D = dw.filters()
    d = dw.d
    ref = torch.cat([torch.einsum("eh,hoi,ei->eo", Y, D[c], x[src][:, c * d:(c + 1) * d]) for c in range(dw.fields)], 1)
    assert float((got - ref).abs().max() / ref.abs().max()) < 1e-5, "= the direct per-edge, per-field computation"
    loop = torch.stack([dw.template.basissampler.expand_on_probe(dw.weights[c]) for c in range(dw.fields)])
    assert float((D - loop).abs().max() / loop.abs().max()) < 1e-5, "batched filters = per-field expand_on_probe"


@pytest.mark.parametrize("learn", [False, True], ids=["fixed", "learnable-uniform"])
def test_depthwise_attention(s, learn, lid):
    a = attention(s, learn, lid, depthwise=True)
    assert max(eq_errors(a, s, call_attention)) < 1e-4
    if learn:
        full = attention(s, True, lid)
        n_full = sum(c.weights.numel() for c in (full.query, full.key, full.value))
        n_dw = sum(k.weights.numel() for k in (a.dw_query, a.dw_key, a.dw_value)) + \
            sum(p.numel() for m in (a.mix_query, a.mix_key, a.mix_value) for p in m.parameters())
        assert n_dw < n_full, "fewer kernel weights than full kernels"


def block(s, learn, lid):
    return EquiformerBlock(s["t"], heads=2, learnable_eq=learn, layer_id=lid(), **KW)


@pytest.mark.parametrize("learn", [False, True], ids=["fixed", "learnable-uniform"])
def test_block_equivariant(s, learn, lid):
    assert max(eq_errors(block(s, learn, lid), s, call_block)) < 1e-4


def test_block_likelihood_and_gradients(s, lid):
    b = block(s, True, lid)
    maps = maps_of(b)
    assert {m.layer_id for m in maps} == {b.layer_id}, "one likelihood for attention and feed-forward"
    randomise(b, 0.3)
    assert min(eq_errors(b, s, call_block)) > 1e-3, "non-uniform likelihood: not equivariant"
    for p in b.parameters():
        p.grad = None
    call_block(b, GeometricTensor(s["x"], s["t"], s["pos"]), s["ei"], s["pos"]).square().sum().backward()
    parts = {"likelihood": [m._leaf() for m in maps],
             "depthwise kernels": [b.attn.dw_key.weights, b.attn.dw_value.weights, b.attn.dw_query.weights,
                                   b.attn.attn_weight],
             "linear maps": [p for m in (b.attn.mix_key, b.attn.mix_value, b.attn.mix_query) for p in m.parameters()],
             "feed-forward": list(b.ffn1.parameters()) + list(b.ffn2.parameters()),
             "layer norms": list(b.norm1.parameters()) + list(b.norm2.parameters())}
    missing = [k for k, v in parts.items()
               if not all(p.grad is not None and float(p.grad.abs().max()) > 0 for p in v if p.requires_grad)]
    assert not missing, f"no gradient for {missing}"


@pytest.mark.slow
@pytest.mark.parametrize("learn", [False, True], ids=["fixed", "learnable"])
def test_network_invariant_features(s, learn, iteration):
    net = SteerablePointNet(group="O3", n_classes=5, channels=4, levels=((0.5, 0.6), (0.5, 1.2)), learn_eq=learn,
                            L_in=2, L_out=4, iteration=iteration(), layer="equiformer", heads=2, blocks=1,
                            max_num_neighbors=4096)
    enc = net.encoder

    def feats(p, n, b):
        h, pp, bb = enc.encode(enc.input_tensor(p, b, n), p, b)[-1]
        e2 = radius_edges(pp, bb, pp, bb, net.final_radius, enc.max_num_neighbors)
        h = net.final_conv(h, e2, edge_delta=(pp[e2[0]] - pp[e2[1]]) / net.final_radius).tensor
        return torch.zeros(2, h.shape[1]).index_add_(0, bb, h)

    p1 = torch.randn(2 * 64, 3) * 0.5
    n1 = torch.nn.functional.normalize(torch.randn(2 * 64, 3), dim=1)
    p2 = torch.randn(2 * 64, 3) * 0.5
    bt = torch.arange(2).repeat_interleave(64)
    Mg = torch.as_tensor(s["gs"].basespace_action(o3_element(s["G"], s["rng"])), dtype=torch.float32)
    with torch.no_grad():
        f1, f2, fg = feats(p1, n1, bt), feats(p2, n1, bt), feats(p1 @ Mg.T, n1 @ Mg.T, bt)
    assert float((f1 - fg).abs().max() / (f1 - f2).abs().max()) < 1e-4
    loss = net(p1, n1, bt, n_clouds=2).square().mean()
    loss.backward()
    assert torch.isfinite(loss)
