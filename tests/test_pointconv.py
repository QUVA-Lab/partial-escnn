"""escnn2's point convolutions (escnn2/pointconv). Port of benchmarks/test_pointconv.py.

1. probe identity: basis at P = Y(P) @ (basis on the harmonic probe)
2. factorised messages vs the per-edge reference (outputs and gradients)
3. parity with escnn.nn.R2PointConv / R3PointConv (fixed equivariance, same weights)
4. equivariance of fixed layers and of learnable ones at the uniform start; non-uniform λ breaks it
5. no rebuilds of the fused maps on new clouds
6. AMP: under bf16 autocast the basis stays fp32 (CUDA)
7. grid and point convolutions get disjoint automatic layer ids
8. direct-sum fusion on the probe matches escnn's per-edge path
"""

import escnn
import pytest
import torch
from escnn.nn import FieldType, GeometricTensor

import escnn2.basissampler_singleblock as sbs
import escnn2.fused_basis as fb
import escnn2.pointconv.factorised as fac
import escnn2.pointconv.rd_point_convolution as rdp
from escnn2 import gspaces as g2
from escnn2.basissampler_blocks import BlocksBasisSampler
from escnn2.kernels.irreps_mapping import _RECOMPUTE_FT
from escnn2.pointconv import R2PointConv, R3PointConv
from escnn2.r3convolution import R3Conv
from _helpers import maps_of, radius_graph, rel

GROUPS = {
    "R3-SO3": (lambda: g2.rot3dOnR3(), 3),
    "R3-O3": (lambda: g2.flipRot3dOnR3(), 3),
    "R2-SO2": (lambda: g2.rot2dOnR2(-1), 2),
    "R2-O2": (lambda: g2.flipRot2dOnR2(-1), 2),
    "R2-C8": (lambda: g2.rot2dOnR2(8), 2),
    "R2-D4": (lambda: g2.flipRot2dOnR2(4), 2),
}


def types(gs):
    irr = [gs.irrep(*i) for i in gs.fibergroup.bl_irreps(2)][:3]
    return FieldType(gs, [gs.trivial_repr] + irr[:2]), FieldType(gs, irr * 2)


def perturb(module, scale=0.4):
    with torch.no_grad():
        for m in maps_of(module):
            m.fts_in.add_(scale * torch.randn_like(m.fts_in))
            _RECOMPUTE_FT[m] = True


def conv_cls(d):
    return R3PointConv if d == 3 else R2PointConv


@pytest.mark.parametrize("learn", [False, True], ids=["fixed", "learnable"])
@pytest.mark.parametrize("group", list(GROUPS))
def test_probe_identity(group, learn, lid):
    mk, d = GROUPS[group]
    gs = mk()
    in_t, out_t = types(gs)
    layer = lid()

    def gen(i_r, o_r):
        kw = dict(learnable=True, layer_id=layer, L=2, L_out=2) if learn else {}
        return gs.build_kernel_basis(i_r, o_r, [0.3] * 3, [0.0, 0.5, 1.0], maximum_frequency=2, **kw)

    bs = BlocksBasisSampler(list(in_t.representations), list(out_t.representations), gen, recompute=learn)
    if learn:
        perturb(bs)
    bs.set_harmonic_probe(d)
    w = torch.randn(bs.dimension())
    P = torch.randn(64, d)
    P[0] = 0                                                       # a point at the origin
    ref = bs._assemble(w, P.shape[0], lambda b: b(P, dynamic=True))
    got = torch.einsum("ph,hoi->poi", bs.compute_harmonics(P), bs.expand_on_probe(w))
    assert rel(got, ref) < 1e-5


def dense_reference(x, filt, src, dst, n_out, aggr):
    """sum_e K(delta_e) x[src_e] at dst_e, with the per-edge filters filt (E, O, I)."""
    msg = torch.einsum("eoi,ei->eo", filt, x[src])
    out = torch.zeros(n_out, msg.shape[1], dtype=msg.dtype, device=msg.device).index_add_(0, dst, msg)
    if aggr == "mean":
        out = out / torch.bincount(dst, minlength=n_out).clamp(min=1).to(msg.dtype)[:, None]
    return out


@pytest.fixture
def factorised_setup(lid, device):
    torch.manual_seed(1)
    gs = g2.rot3dOnR3()
    in_t, out_t = types(gs)
    conv = R3PointConv(in_t, out_t, width=1.0, n_rings=3, learnable_eq=True, layer_id=lid(), L=2, L_out=2).to(device)
    perturb(conv)
    n_in, n_out = 120, 50
    pos = torch.randn(n_in, 3, device=device)
    pos_out = torch.randn(n_out, 3, device=device)
    src = torch.randint(0, n_in, (900,), device=device)
    dst = torch.randint(0, n_out - 5, (900,), device=device)       # the last 5 targets get no edges
    src, dst = torch.cat([src, src[:40]]), torch.cat([dst, dst[:40]])  # duplicate edges
    delta = pos[src] - pos_out[dst]
    delta[:3] = 0                                                  # self-loop-like offsets
    x0 = torch.randn(n_in, in_t.size, device=device)
    return conv, in_t, pos, pos_out, src, dst, delta, x0, n_out


@pytest.mark.parametrize("path", ["A", "B"])
@pytest.mark.parametrize("aggr", ["mean", "add"])
def test_factorised_vs_per_edge(factorised_setup, aggr, path, device):
    conv, _, _, _, src, dst, delta, x0, n_out = factorised_setup
    res = []
    for mode in ("factorised", "reference"):
        conv.zero_grad()
        x = x0.clone().requires_grad_(True)
        if mode == "factorised":
            fac.FACTORISED_PATH = path
            out = fac.factorised_messages(x, conv.basissampler.compute_harmonics(delta), conv.expand_probe_filter(),
                                          src, dst, n_out, aggr=aggr)
            fac.FACTORISED_PATH = None
        else:
            filt = conv.basissampler._assemble(conv.weights, delta.shape[0], lambda b: b(delta, dynamic=True))
            out = dense_reference(x, filt, src, dst, n_out, aggr)
        r = torch.randn(out.shape, generator=torch.Generator(device=device).manual_seed(2), device=device)
        (out * r).sum().backward()
        g_fts = torch.cat([m.fts_in.grad for m in maps_of(conv) if m.fts_in.grad is not None])
        res.append([out.detach(), x.grad, conv.weights.grad.clone(), g_fts])
    errs = dict(zip(["out", "d/dx", "d/dweights", "d/dfts_in"], (rel(a, b) for a, b in zip(*res))))
    assert max(errs.values()) < 1e-5, errs


def test_factorised_module_bipartite(factorised_setup):
    """Through the module: the factorised forward vs escnn's propagate, bipartite edges (out_coords)."""
    conv, in_t, pos, pos_out, src, dst, _, x0, _ = factorised_setup
    x = GeometricTensor(x0, in_t, pos)
    outs = []
    for flag in (True, False):
        rdp.FACTORISED_POINTCONV = flag
        outs.append(conv(x, torch.stack([src, dst]), out_coords=pos_out).tensor.detach())
    assert rel(*outs) < 1e-5


@pytest.mark.parametrize("factorised", [True, False], ids=["factorised", "propagate"])
@pytest.mark.parametrize("group", ["R3-SO3", "R2-SO2", "R2-O2"])
def test_escnn_parity(group, factorised):
    mk, d = GROUPS[group]
    gs = mk()
    in_t, out_t = types(gs)
    ours = conv_cls(d)(in_t, out_t, width=1.0, n_rings=3)
    ref = (escnn.nn.R3PointConv if d == 3 else escnn.nn.R2PointConv)(in_t, out_t, width=1.0, n_rings=3)
    ref.weights.data.copy_(ours.weights.data)
    if ref.bias is not None and ours.bias is not None:
        ref.bias.data.copy_(torch.randn_like(ref.bias))
        ours.bias.data.copy_(ref.bias.data)
    pos = torch.randn(150, d)
    ei = radius_graph(pos, 0.9)
    x = GeometricTensor(torch.randn(150, in_t.size), in_t, pos)
    rdp.FACTORISED_POINTCONV = factorised
    assert rel(ours(x, ei).tensor, ref(x, ei).tensor) < 1e-5


@pytest.mark.parametrize("learn", [False, True], ids=["fixed", "learnable"])
@pytest.mark.parametrize("group", list(GROUPS))
def test_equivariance(group, learn, lid):
    mk, d = GROUPS[group]
    gs = mk()
    in_t, out_t = types(gs)
    conv = conv_cls(d)(in_t, out_t, width=1.0, n_rings=3, learnable_eq=learn, layer_id=lid(), L=2, L_out=2)
    err = max(e for _, e in conv.check_equivariance(assertion=False, verbose=False))
    assert err < 1e-5
    if learn:
        perturb(conv, 1.0)
        conv.train()
        err2 = max(e for _, e in conv.check_equivariance(assertion=False, verbose=False))
        assert err2 > 10 * max(err, 1e-7), "a non-uniform likelihood breaks equivariance"


def test_no_rebuild_on_new_clouds(lid, device, monkeypatch):
    counts = {"basis": 0, "ds": 0}
    orig_b, orig_d = sbs.build_fused_basis, sbs.build_fused_direct_sum

    def cb(*a, **k):
        counts["basis"] += 1
        return orig_b(*a, **k)

    def cd(*a, **k):
        counts["ds"] += 1
        return orig_d(*a, **k)

    monkeypatch.setattr(sbs, "build_fused_basis", cb)
    monkeypatch.setattr(sbs, "build_fused_direct_sum", cd)
    gs = g2.rot3dOnR3()
    in_t, out_t = types(gs)
    conv = R3PointConv(in_t, out_t, width=1.0, n_rings=3, learnable_eq=True, layer_id=lid(), L=2, L_out=2).to(device)
    n_blocks = len(conv.basissampler._representations_pairs)
    for _ in range(5):
        pos = torch.randn(100, 3, device=device)
        y = conv(GeometricTensor(torch.randn(100, in_t.size, device=device), in_t, pos), radius_graph(pos, 1.0))
        y.tensor.sum().backward()
    assert counts["basis"] <= n_blocks and counts["ds"] <= n_blocks, counts


@pytest.mark.cuda
def test_amp_basis_stays_fp32(lid):
    gs = g2.rot3dOnR3()
    in_t, out_t = types(gs)
    conv = R3PointConv(in_t, out_t, width=1.0, n_rings=3, learnable_eq=True, layer_id=lid(), L=2, L_out=2).cuda()
    perturb(conv)
    pos = torch.randn(100, 3, device="cuda")
    x = GeometricTensor(torch.randn(100, in_t.size, device="cuda"), in_t, pos)
    blocks = [getattr(conv.basissampler, f"block_sampler_{io}") for io in conv.basissampler._representations_pairs]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = conv(x, radius_graph(pos, 1.0))
        probe_amp = [b.sample_probe().detach().clone() for b in blocks]
        Y = conv.basissampler.compute_harmonics(pos[:10])
    y.tensor.float().sum().backward()
    ims = maps_of(conv)
    assert all(p.dtype == torch.float32 for p in probe_amp) and Y.dtype == torch.float32
    assert all(m.fts_out.dtype == torch.float32 for m in ims)
    assert all(m.fts_in.grad is not None and bool(torch.isfinite(m.fts_in.grad).all()) for m in ims)
    for b in blocks:
        b._invalidate_fused()
    for m in conv.modules():
        if hasattr(m, "_coeff_map"):
            m._coeff_map = None   # force a rebuild, in fp32 this time
    probe_fp32 = [b.sample_probe().detach() for b in blocks]
    assert max(rel(a, b) for a, b in zip(probe_amp, probe_fp32)) < 1e-5, "maps built under autocast = fp32-built"


def test_automatic_layer_ids_disjoint():
    gs = g2.rot3dOnR3()
    in_t, out_t = types(gs)
    a = R3Conv(in_t, out_t, kernel_size=3, learnable_eq=True, L=2, L_out=2)
    b = R3PointConv(in_t, out_t, width=1.0, n_rings=3, learnable_eq=True, L=2, L_out=2)
    c = R3Conv(in_t, out_t, kernel_size=3, learnable_eq=True, L=2, L_out=2)
    assert len({a.layer_id, b.layer_id, c.layer_id}) == 3


@pytest.mark.parametrize("group", ["R3-SO3", "R3-O3"])
def test_direct_sum_fusion_on_probe(group, lid, device, monkeypatch):
    """With the basis-level map over budget the factorised layer still matches escnn's per-edge path."""
    monkeypatch.setattr(fb.build_fused_basis, "__defaults__", (0,))   # budget 0: always decline
    torch.manual_seed(8)
    gs = GROUPS[group][0]()
    in_t, out_t = types(gs)
    conv = R3PointConv(in_t, out_t, width=1.0, n_rings=3, learnable_eq=True, layer_id=lid(), L=2, L_out=2).to(device)
    perturb(conv)
    pos = torch.randn(120, 3, device=device)
    ei = radius_graph(pos, 1.0)
    x = GeometricTensor(torch.randn(120, in_t.size, device=device), in_t, pos)
    outs = []
    for flag in (True, False):
        rdp.FACTORISED_POINTCONV = flag
        outs.append(conv(x, ei).tensor.detach())
    blocks = [getattr(conv.basissampler, f"block_sampler_{io}") for io in conv.basissampler._representations_pairs]
    assert sum(b._fused_ds not in (None, False) for b in blocks) == len(blocks), "every block direct-sum fused"
    assert rel(*outs) < 1e-5
