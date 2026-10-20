"""Correctness of escnn2's point convolutions (escnn2/pointconv).

    cd benchmarks
    python test_pointconv.py

1. probe identity: the basis at points P equals Y(P) @ (basis on the harmonic probe),
   fixed and learnable bases, R2 and R3 groups, points at the origin included
2. factorised messages vs the per-edge reference (filter evaluated at every edge):
   mean / add, both association orders, bipartite edges, duplicate edges and
   self-loops, target nodes without edges; outputs and gradients
3. parity with escnn.nn.R2PointConv / R3PointConv (fixed equivariance, same weights),
   for the factorised path and for escnn's own propagate path
4. equivariance: fixed layers, and learnable layers at their uniform initialisation;
   a non-uniform likelihood breaks it (sanity check)
5. no rebuilds: forwards on new clouds never rebuild the fused maps
6. AMP: under bf16 autocast the basis stays fp32 and maps built under autocast equal
   fp32-built ones
7. layer ids: grid and point convolutions get disjoint automatic ids
8. direct-sum fusion on the probe: with the basis-level map over budget (as for the
   larger O(3) bases) the factorised layer still matches escnn's per-edge path
"""

import sys

import torch

import common  # noqa: F401  (sets up sys.path)
import escnn
import escnn2.basissampler_singleblock as sbs
import escnn2.pointconv.factorised as fac
import escnn2.pointconv.rd_point_convolution as rdp
from escnn.nn import FieldType, GeometricTensor
from escnn2 import gspaces as g2
from escnn2.basissampler_blocks import BlocksBasisSampler
from escnn2.kernels.irreps_mapping import IrrepsMapFourierBLact
from escnn2.pointconv import R2PointConv, R3PointConv

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
DEV = "cuda" if torch.cuda.is_available() else "cpu"
_LID = [20000]


def lid():
    _LID[0] += 10
    return _LID[0]


def rel(a, b, floor=1e-12):
    scale = max(a.abs().max().item(), b.abs().max().item(), floor)
    return (a - b).abs().max().item() / scale


def perturb(module, scale=0.4):
    with torch.no_grad():
        for m in module.modules():
            if isinstance(m, IrrepsMapFourierBLact):
                m.fts_in.add_(scale * torch.randn_like(m.fts_in))


class Checker:
    def __init__(self):
        self.ok = True

    def __call__(self, cond, label, detail=""):
        print(f"  [{'PASS' if cond else 'FAIL'}] {label}{': ' + detail if detail else ''}")
        self.ok &= bool(cond)


GROUPS = [
    ("R3 SO3", lambda: g2.rot3dOnR3(), 3),
    ("R3 O3", lambda: g2.flipRot3dOnR3(), 3),
    ("R2 SO2", lambda: g2.rot2dOnR2(-1), 2),
    ("R2 O2", lambda: g2.flipRot2dOnR2(-1), 2),
    ("R2 C8", lambda: g2.rot2dOnR2(8), 2),
    ("R2 D4", lambda: g2.flipRot2dOnR2(4), 2),
]


def types(gs):
    G = gs.fibergroup
    irr = [gs.irrep(*i) for i in G.bl_irreps(2)][:3]
    return FieldType(gs, [gs.trivial_repr] + irr[:2]), FieldType(gs, irr * 2)


def conv_cls(d):
    return R3PointConv if d == 3 else R2PointConv


def test_probe_identity(chk):
    print("1. probe identity")
    for name, mk, d in GROUPS:
        gs = mk()
        in_t, out_t = types(gs)
        for learn in (False, True):
            layer = lid()

            def gen(i_r, o_r, learn=learn, layer=layer):
                kw = dict(learnable=True, layer_id=layer, L=2, L_out=2) if learn else {}
                return gs.build_kernel_basis(i_r, o_r, [0.3] * 3, [0.0, 0.5, 1.0], maximum_frequency=2, **kw)

            bs = BlocksBasisSampler(list(in_t.representations), list(out_t.representations), gen,
                                    recompute=learn)
            if learn:
                perturb(bs)
            bs.set_harmonic_probe(d)
            w = torch.randn(bs.dimension())
            P = torch.randn(64, d)
            P[0] = 0
            ref = bs._assemble(w, P.shape[0], lambda b: b(P, dynamic=True))
            got = torch.einsum("ph,hoi->poi", bs.compute_harmonics(P), bs.expand_on_probe(w))
            e = rel(got, ref)
            chk(e < 1e-5, f"{name:7s} {'learnable' if learn else 'fixed':9s}",
                f"dim {bs.dimension()}, H' {bs._probe_rows}, rel err {e:.1e}")


def dense_reference(x, filt, src, dst, n_out, aggr):
    """sum_e K(delta_e) x[src_e] at dst_e, with the per-edge filters filt (E, O, I)."""
    msg = torch.einsum("eoi,ei->eo", filt, x[src])
    out = torch.zeros(n_out, msg.shape[1], dtype=msg.dtype, device=msg.device).index_add_(0, dst, msg)
    if aggr == "mean":
        deg = torch.bincount(dst, minlength=n_out).clamp(min=1).to(msg.dtype)
        out = out / deg[:, None]
    return out


def test_factorised(chk):
    print("2. factorised messages vs the per-edge reference")
    torch.manual_seed(1)
    gs = g2.rot3dOnR3()
    in_t, out_t = types(gs)
    conv = R3PointConv(in_t, out_t, width=1.0, n_rings=3, learnable_eq=True,
                       layer_id=lid(), L=2, L_out=2).to(DEV)
    perturb(conv)
    n_in, n_out = 120, 50
    pos = torch.randn(n_in, 3, device=DEV)
    pos_out = torch.randn(n_out, 3, device=DEV)
    src = torch.randint(0, n_in, (900,), device=DEV)
    dst = torch.randint(0, n_out - 5, (900,), device=DEV)       # last 5 targets get no edges
    src = torch.cat([src, src[:40]])                              # duplicate edges
    dst = torch.cat([dst, dst[:40]])
    delta = pos[src] - pos_out[dst]
    delta[:3] = 0                                                 # self-loop-like offsets
    x0 = torch.randn(n_in, in_t.size, device=DEV)
    for aggr in ("mean", "add"):
        for path in ("A", "B"):
            res = []
            for mode in ("factorised", "reference"):
                conv.zero_grad()
                x = x0.clone().requires_grad_(True)
                Y = conv.basissampler.compute_harmonics(delta)
                D = conv.expand_probe_filter()
                if mode == "factorised":
                    fac.FACTORISED_PATH = path
                    out = fac.factorised_messages(x, Y, D, src, dst, n_out, aggr=aggr)
                    fac.FACTORISED_PATH = None
                else:
                    filt = conv.basissampler._assemble(
                        conv.weights, delta.shape[0], lambda b: b(delta, dynamic=True))
                    out = dense_reference(x, filt, src, dst, n_out, aggr)
                r = torch.randn(out.shape, generator=torch.Generator(device=DEV).manual_seed(2), device=DEV)
                (out * r).sum().backward()
                ims = [m for m in conv.modules() if isinstance(m, IrrepsMapFourierBLact)]
                gx, gw = x.grad, conv.weights.grad
                g_fts = [m.fts_in.grad for m in ims]
                assert gx is not None and gw is not None
                res.append([out.detach(), gx, gw.clone(),
                            torch.cat([g for g in g_fts if g is not None])])
            errs = [rel(a, b) for a, b in zip(*res)]
            chk(max(errs) < 1e-5, f"aggr={aggr:4s} path {path}",
                "out {:.1e}, d/dx {:.1e}, d/dweights {:.1e}, d/dfts_in {:.1e}".format(*errs))
    # through the module: factorised forward vs escnn's propagate, bipartite
    x = GeometricTensor(x0, in_t, pos)
    ei = torch.stack([src, dst])
    outs = []
    for flag in (True, False):
        rdp.FACTORISED_POINTCONV = flag
        outs.append(conv(x, ei, out_coords=pos_out).tensor.detach())
    rdp.FACTORISED_POINTCONV = True
    e = rel(*outs)
    chk(e < 1e-5, "module, bipartite (out_coords): factorised vs propagate", f"rel err {e:.1e}")


def test_escnn_parity(chk):
    print("3. parity with escnn (fixed equivariance)")
    torch.manual_seed(3)
    for name, mk, d in [GROUPS[0], GROUPS[2], GROUPS[3]]:
        gs = mk()
        in_t, out_t = types(gs)
        ours = conv_cls(d)(in_t, out_t, width=1.0, n_rings=3)
        ref = (escnn.nn.R3PointConv if d == 3 else escnn.nn.R2PointConv)(in_t, out_t, width=1.0, n_rings=3)
        ref.weights.data.copy_(ours.weights.data)
        if ref.bias is not None and ours.bias is not None:
            ref.bias.data.copy_(torch.randn_like(ref.bias))
            ours.bias.data.copy_(ref.bias.data)
        pos = torch.randn(150, d)
        ei = torch.nonzero(torch.cdist(pos, pos) < 0.9).T.contiguous()
        x = GeometricTensor(torch.randn(150, in_t.size), in_t, pos)
        y_ref = ref(x, ei).tensor
        for flag in (True, False):
            rdp.FACTORISED_POINTCONV = flag
            e = rel(ours(x, ei).tensor, y_ref)
            chk(e < 1e-5, f"{name:7s} {'factorised' if flag else 'propagate ':10s} vs escnn", f"rel err {e:.1e}")
        rdp.FACTORISED_POINTCONV = True


def test_equivariance(chk):
    print("4. equivariance")
    torch.manual_seed(4)
    for name, mk, d in GROUPS:
        gs = mk()
        in_t, out_t = types(gs)
        for learn in (False, True):
            conv = conv_cls(d)(in_t, out_t, width=1.0, n_rings=3, learnable_eq=learn,
                               layer_id=lid(), L=2, L_out=2)
            err = max(e for _, e in conv.check_equivariance(assertion=False, verbose=False))
            chk(err < 1e-5, f"{name:7s} {'learnable (uniform)' if learn else 'fixed':19s}", f"mean err {err:.1e}")
            if learn:
                perturb(conv, 1.0)
                conv.train()  # refresh the likelihood on the next forward
                for m in conv.modules():
                    if isinstance(m, IrrepsMapFourierBLact):
                        from escnn2.kernels.irreps_mapping import _RECOMPUTE_FT
                        _RECOMPUTE_FT[m] = True
                err2 = max(e for _, e in conv.check_equivariance(assertion=False, verbose=False))
                chk(err2 > 10 * max(err, 1e-7), f"{name:7s} learnable (non-uniform) breaks it",
                    f"mean err {err2:.1e}")


def test_no_rebuild(chk):
    print("5. no rebuilds on new clouds")
    counts = {"basis": 0, "ds": 0}
    orig_b, orig_d = sbs.build_fused_basis, sbs.build_fused_direct_sum

    def cb(*a, **k):
        counts["basis"] += 1
        return orig_b(*a, **k)

    def cd(*a, **k):
        counts["ds"] += 1
        return orig_d(*a, **k)

    sbs.build_fused_basis, sbs.build_fused_direct_sum = cb, cd
    try:
        gs = g2.rot3dOnR3()
        in_t, out_t = types(gs)
        conv = R3PointConv(in_t, out_t, width=1.0, n_rings=3, learnable_eq=True,
                           layer_id=lid(), L=2, L_out=2).to(DEV)
        n_blocks = len(conv.basissampler._representations_pairs)
        for _ in range(5):
            pos = torch.randn(100, 3, device=DEV)
            ei = torch.nonzero(torch.cdist(pos, pos) < 1.0).T.contiguous()
            y = conv(GeometricTensor(torch.randn(100, in_t.size, device=DEV), in_t, pos), ei)
            y.tensor.sum().backward()
    finally:
        sbs.build_fused_basis, sbs.build_fused_direct_sum = orig_b, orig_d
    chk(counts["basis"] <= n_blocks and counts["ds"] <= n_blocks,
        "fused maps built at most once per block over 5 clouds",
        f"{counts['basis']} basis-level, {counts['ds']} direct-sum builds, {n_blocks} blocks")


def test_amp(chk):
    print("6. AMP (bf16 autocast)")
    if DEV != "cuda":
        print("  [SKIP] needs CUDA")
        return
    torch.manual_seed(6)
    gs = g2.rot3dOnR3()
    in_t, out_t = types(gs)
    conv = R3PointConv(in_t, out_t, width=1.0, n_rings=3, learnable_eq=True,
                       layer_id=lid(), L=2, L_out=2).to(DEV)
    perturb(conv)
    pos = torch.randn(100, 3, device=DEV)
    ei = torch.nonzero(torch.cdist(pos, pos) < 1.0).T.contiguous()
    x = GeometricTensor(torch.randn(100, in_t.size, device=DEV), in_t, pos)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = conv(x, ei)
        probe_amp = [b.sample_probe().detach().clone() for b in
                     (getattr(conv.basissampler, f"block_sampler_{io}")
                      for io in conv.basissampler._representations_pairs)]
        Y = conv.basissampler.compute_harmonics(pos[:10])
    y.tensor.float().sum().backward()
    ims = [m for m in conv.modules() if isinstance(m, IrrepsMapFourierBLact)]
    chk(all(p.dtype == torch.float32 for p in probe_amp) and Y.dtype == torch.float32,
        "basis on the probe and harmonics are fp32 under autocast")
    chk(all(m.fts_out.dtype == torch.float32 for m in ims), "fts_out fp32")
    chk(all(m.fts_in.grad is not None and bool(torch.isfinite(m.fts_in.grad).all()) for m in ims),
        "fts_in.grad finite")
    blocks = [getattr(conv.basissampler, f"block_sampler_{io}") for io in conv.basissampler._representations_pairs]
    for b in blocks:
        b._invalidate_fused()
    for m in conv.modules():
        if hasattr(m, "_coeff_map"):
            setattr(m, "_coeff_map", None)   # force a rebuild, in fp32 this time
    probe_fp32 = [b.sample_probe().detach() for b in blocks]
    e = max(rel(a, b) for a, b in zip(probe_amp, probe_fp32))
    chk(e < 1e-5, "maps built under autocast equal fp32-built maps", f"rel err {e:.1e}")


def test_layer_ids(chk):
    print("7. layer ids")
    from escnn2.r3convolution import R3Conv
    gs = g2.rot3dOnR3()
    in_t, out_t = types(gs)
    a = R3Conv(in_t, out_t, kernel_size=3, learnable_eq=True, L=2, L_out=2)
    b = R3PointConv(in_t, out_t, width=1.0, n_rings=3, learnable_eq=True, L=2, L_out=2)
    c = R3Conv(in_t, out_t, kernel_size=3, learnable_eq=True, L=2, L_out=2)
    ids = [a.layer_id, b.layer_id, c.layer_id]
    chk(len(set(ids)) == 3, "automatic ids of grid and point convs are disjoint", str(ids))


def test_direct_sum_probe(chk):
    print("8. direct-sum fusion on the probe (basis-level map over budget)")
    import escnn2.fused_basis as fb
    saved = fb.build_fused_basis.__defaults__
    fb.build_fused_basis.__defaults__ = (0,)          # budget 0: always decline
    try:
        torch.manual_seed(8)
        for name, mk in (("R3 SO3", g2.rot3dOnR3), ("R3 O3", g2.flipRot3dOnR3)):
            gs = mk()
            in_t, out_t = types(gs)
            conv = R3PointConv(in_t, out_t, width=1.0, n_rings=3, learnable_eq=True,
                               layer_id=lid(), L=2, L_out=2).to(DEV)
            perturb(conv)
            pos = torch.randn(120, 3, device=DEV)
            ei = torch.nonzero(torch.cdist(pos, pos) < 1.0).T.contiguous()
            x = GeometricTensor(torch.randn(120, in_t.size, device=DEV), in_t, pos)
            outs = []
            for flag in (True, False):
                rdp.FACTORISED_POINTCONV = flag
                outs.append(conv(x, ei).tensor.detach())
            rdp.FACTORISED_POINTCONV = True
            blocks = [getattr(conv.basissampler, f"block_sampler_{io}")
                      for io in conv.basissampler._representations_pairs]
            n_ds = sum(b._fused_ds not in (None, False) for b in blocks)
            e = rel(*outs)
            chk(e < 1e-5 and n_ds == len(blocks), f"{name}: factorised (direct-sum) vs propagate",
                f"rel err {e:.1e}, direct-sum fused {n_ds}/{len(blocks)} blocks")
    finally:
        fb.build_fused_basis.__defaults__ = saved


def main():
    chk = Checker()
    for t in (test_probe_identity, test_factorised, test_escnn_parity, test_equivariance,
              test_no_rebuild, test_amp, test_layer_ids, test_direct_sum_probe):
        t(chk)
    print("PASS" if chk.ok else "FAIL")
    return 0 if chk.ok else 1


if __name__ == "__main__":
    sys.exit(main())
