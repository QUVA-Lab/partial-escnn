"""Tied symmetry breaking (escnn2.tied_breaking).

    cd benchmarks
    python test_tied_breaking.py

For learnable R2Conv (O(2), SO(2)), R3Conv (O(3)), Linear (O(3)) and R3PointConv (O(3)), with the fused
basis maps on and off:

1. off (TIED_BREAKING = None): the kernel is exactly the original one
2. uniform likelihood: the kernel equals its equivariant part K_0, tied or not (no breaking)
3. non-uniform likelihood: tied, the breaking ||K - K_0|| is non-zero, and scaling all weights by c scales the
   tied kernel by c (the breaking-to-equivariant ratio is set by lambda, not by the weights' scale)
4. the loophole: multiplying the weights that only feed the breaking (no equivariant part) by 10 inflates the
   untied breaking fraction ||K - K_0|| / ||K|| (by > 0.1); tied, it changes by < 0.01
5. gradients reach the weights and the likelihood when tied
6. a SteerablePointNet with tied layers: a training step runs, and at the uniform start the network is
   unchanged by tying
7. eval mode uses the tied kernel too (the point convolutions cache their filter in train(False); a
   regression: the cache once bypassed the tying, so evaluation ran untied filters)
8. a layer whose weights are all zero (e.g. a zero-initialised position kernel) has finite gradients when tied
9. batched expansions (TIED_BATCHED: one torch.func.vmap'ed expansion for the equivariant part and the probes)
   give the same tied kernel and gradients as one-by-one expansions, without falling back to the loop
10. the Gram implementation (TIED_METHOD = "gram", one expansion) equals the exact reference
   K_0 + alpha ||K_0|| A_w lambda_perp / n(w) with n(w)^2 = ||A_w||_F^2 / F_perp summed over every unit vector
   (kernel and gradients); reports the 4-probe estimate's error in n(w)
"""

import sys

import numpy as np
import torch

import common  # noqa: F401  (sets up sys.path)
import escnn2.basissampler_singleblock as bss
import escnn2.tied_breaking as tb
from escnn.nn import FieldType
from escnn2 import gspaces as g2
from escnn2.kernels.irreps_mapping import IrrepsMapFourierBLact, _RECOMPUTE_FT
from escnn2.linear import Linear
from escnn2.pointconv import R3PointConv
from escnn2.pointconv.point_attention import point_type
from escnn2.r2convolution import R2Conv
from escnn2.r3convolution import R3Conv

torch.manual_seed(0)
_LID = [61000]
OK = [True]


def lid():
    _LID[0] += 10
    return _LID[0]


def check(cond, label, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {label}{': ' + detail if detail else ''}")
    OK[0] &= bool(cond)


def maps_of(m):
    return list(dict.fromkeys(x for x in m.modules() if isinstance(x, IrrepsMapFourierBLact)))


def randomise(m, scale=0.3, seed=1):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for im in maps_of(m):
            leaf = im._leaf()
            leaf.add_(scale * torch.randn(leaf.shape, generator=g).to(leaf))
            _RECOMPUTE_FT[im] = True


def layers():
    """(name, constructor, expand function) for each layer kind."""
    gs2o, gs2s, gs3 = g2.flipRot2dOnR2(-1), g2.rot2dOnR2(-1), g2.flipRot3dOnR3()
    kw = dict(learnable_eq=True, L=2, L_out=4)

    def conv2(gs):
        def make():
            t_in = FieldType(gs, [gs.trivial_repr] + [gs.irrep(*gs.fibergroup.bl_irreps(1)[-1])])
            t_out = FieldType(gs, [gs.trivial_repr] * 2 + [gs.irrep(*gs.fibergroup.bl_irreps(1)[-1])] * 2)
            return R2Conv(t_in, t_out, 5, padding=2, layer_id=lid(), **kw)
        return make

    def conv3():
        t_in = FieldType(gs3, [gs3.trivial_repr, gs3.basespace_action])
        t_out = FieldType(gs3, [gs3.trivial_repr, gs3.basespace_action] * 2)
        return R3Conv(t_in, t_out, 3, padding=1, layer_id=lid(), **kw)

    def linear():
        t = FieldType(gs3, [gs3.trivial_repr, gs3.basespace_action] * 2)
        return Linear(point_type(t), point_type(t), layer_id=lid(), **kw)

    def pconv():
        t_in = FieldType(gs3, [gs3.trivial_repr, gs3.basespace_action])
        t_out = FieldType(gs3, [gs3.trivial_repr, gs3.basespace_action] * 2)
        return R3PointConv(t_in, t_out, width=1.0, n_rings=3, frequencies_cutoff=2.0, layer_id=lid(), **kw)

    def kernel(m):
        if isinstance(m, R3PointConv):
            return m.expand_probe_filter()
        return m.expand_parameters()[0]

    def raw(m):
        if isinstance(m, R3PointConv):
            return lambda: m.basissampler.expand_on_probe(m.weights)
        if isinstance(m, Linear):
            return lambda: m.basisexpansion(m.weights, m._point)
        return lambda: m.basisexpansion(m.weights, m.grid.type(m.weights.dtype))

    return [("R2Conv O(2)", conv2(gs2o)), ("R2Conv SO(2)", conv2(gs2s)), ("R3Conv O(3)", conv3),
            ("Linear O(3)", linear), ("R3PointConv O(3)", pconv)], kernel, raw


def breaking_only_weights(m, raw):
    """Indices of the weights whose basis elements have no equivariant part (K_0 of a unit weight is ~0)."""
    w0 = m.weights.detach().clone()
    out = []
    with torch.no_grad():
        for i in range(w0.numel()):
            m.weights.zero_()
            m.weights[i] = 1.0
            K, K0, _ = tb._parts(m, raw(m))
            if float(K0.norm()) < 1e-6 * max(float(K.norm()), 1e-12) or float(K0.norm()) < 1e-9:
                out.append(i)
        m.weights.copy_(w0)
    return out


def exact_reference(m, raw, alpha):
    """The tied kernel with the exact n(w): every non-trivial unit coefficient vector instead of the probes."""
    maps = tb._maps(m)
    for im in maps:
        im.get_fourier_transforms([])
    batch, n_perp = [], 0
    for im in maps:
        f = im.fts_out
        mask = tb._trivial_mask(im, f)
        units = torch.eye(f.numel(), dtype=f.dtype, device=f.device)[mask == 0]
        n_perp += units.shape[0]
        batch.append((f, mask, units))
    total = sum(u.shape[0] for _, _, u in batch)
    rows, off = [], 0
    for f, mask, units in batch:
        # rows: trivial part, non-trivial part, then the unit vectors of every map (zeros for the other maps)
        U = torch.zeros(total, f.numel(), dtype=f.dtype, device=f.device)
        U[off:off + units.shape[0]] = units
        off += units.shape[0]
        rows.append(torch.cat([torch.stack([(f * mask).detach(), f * (1 - mask)]), U]))
    Ks = tb._evaluate_many(raw(m), maps, rows).float()
    K0, brk, KU = Ks[0], Ks[1], Ks[2:]
    n2 = KU.square().flatten(1).sum(1).sum() / n_perp
    out = K0 + alpha * (K0.square().sum() + tb._EPS).sqrt() * brk / (n2 + tb._EPS).sqrt()
    return out, float(n2.sqrt())


def run(fused):
    bss.FUSE_LEARNABLE_BASIS = fused
    print(f"=== fused basis maps {'on' if fused else 'off'}")
    specs, kernel, raw = layers()
    for name, make in specs:
        print(f"--- {name}")
        tb.TIED_BREAKING = None
        m = make()
        K_off = kernel(m).detach().clone()
        K_raw = raw(m)().detach()
        K_cmp = K_raw if isinstance(m, R3PointConv) else K_raw.permute(1, 2, 0).reshape(K_off.shape)
        d_off = float((K_off - K_cmp).norm() / K_cmp.norm())
        check(d_off < 1e-6, "1. off: kernel unchanged", f"{d_off:.1e}")
        _, K0, _ = tb._parts(m, raw(m))
        d0 = float((K_raw - K0).norm() / K_raw.norm())
        tb.TIED_BREAKING = 0.5
        K_tied = kernel(m).detach()
        d1 = float((K_tied - K_off).norm() / K_off.norm())
        check(d0 < 1e-5 and d1 < 1e-5, "2. uniform: K = K_0, tied = untied", f"{d0:.1e}, {d1:.1e}")

        randomise(m)
        Kt = kernel(m).detach().clone()
        _, K0, _ = tb._parts(m, raw(m))
        brk = float((Kt - (K0.permute(1, 2, 0) if Kt.shape != K0.shape else K0).reshape(Kt.shape)).norm() / Kt.norm())
        with torch.no_grad():
            m.weights.mul_(3.0)
        Kt3 = kernel(m).detach()
        with torch.no_grad():
            m.weights.div_(3.0)
        sc = float((Kt3 - 3 * Kt).norm() / (3 * Kt).norm())
        check(brk > 1e-3 and sc < 1e-4, "3. tied: breaking > 0, homogeneous in the weights", f"breaking {brk:.3f}, scale {sc:.1e}")

        idx = breaking_only_weights(m, raw)
        if idx:
            def frac():
                tb_save = tb.TIED_BREAKING
                f_t = tb.breaking_fraction(m, raw(m))
                tb.TIED_BREAKING = None
                f_u = tb.breaking_fraction(m, raw(m))
                tb.TIED_BREAKING = tb_save
                return f_u, f_t
            u0, t0 = frac()
            with torch.no_grad():
                m.weights[idx] *= 10
            u1, t1 = frac()
            with torch.no_grad():
                m.weights[idx] /= 10
            check(u1 - u0 > 0.1 and abs(t1 - t0) < 0.01,
                  f"4. inflating the {len(idx)} breaking-only weights x10", f"untied {u0:.3f} -> {u1:.3f}, tied {t0:.3f} -> {t1:.3f}")
        else:
            print("  (4. no breaking-only weights in this layer)")

        import warnings as _w
        res = []
        for batched in (False, True):
            tb.TIED_BATCHED = batched
            tb._evaluate_many._warned = False      # report every fall-back
            m.zero_grad()
            with _w.catch_warnings(record=True) as caught:
                _w.simplefilter("always")
                Kb = kernel(m)
                Kb.square().sum().backward()
            res.append((Kb.detach().clone(), m.weights.grad.clone(), maps_of(m)[0]._leaf().grad.clone(),
                        any("vmap" in str(c.message) for c in caught)))
        dK = float((res[1][0] - res[0][0]).norm() / res[0][0].norm())
        dw = float((res[1][1] - res[0][1]).norm() / res[0][1].norm())
        dl = float((res[1][2] - res[0][2]).norm() / res[0][2].norm().clamp_min(1e-12))
        check(dK < 1e-5 and dw < 1e-4 and dl < 1e-4 and not res[1][3], "9. batched = one by one (kernel, grads)",
              f"kernel {dK:.1e}, weights {dw:.1e}, lambda {dl:.1e}{', FELL BACK' if res[1][3] else ''}")
        tb.TIED_BATCHED = True
        tb_save = tb.TIED_BREAKING
        R = torch.randn(kernel(m).shape, generator=torch.Generator().manual_seed(3))
        grads = []
        for ref in (True, False):
            m.zero_grad()
            if ref:
                K_ref, n_exact = exact_reference(m, raw, tb.TIED_BREAKING)
                K_ref = K_ref if isinstance(m, R3PointConv) else K_ref.permute(1, 2, 0).reshape(R.shape)
                K = K_ref
            else:
                K = kernel(m)
            (K.float() * R).sum().backward()
            grads.append((K.detach().clone(), m.weights.grad.clone(), maps_of(m)[0]._leaf().grad.clone()))
        dK = float((grads[1][0] - grads[0][0]).norm() / grads[0][0].norm())
        dw = float((grads[1][1] - grads[0][1]).norm() / grads[0][1].norm())
        dl = float((grads[1][2] - grads[0][2]).norm() / grads[0][2].norm().clamp_min(1e-12))
        with torch.no_grad():
            maps = tb._maps(m)
            probes = tb._probes(m, maps, tb.TIED_PROBES)
            KP = tb._evaluate_many(raw(m), maps, [torch.stack([z[i] for z in probes]) for i in range(len(maps))])
            n_probe = float(KP.float().square().flatten(1).sum(1).mean().sqrt())
        check(dK < 1e-5 and dw < 1e-4 and dl < 1e-4, "10. gram = exact reference (kernel, grads)",
              f"kernel {dK:.1e}, weights {dw:.1e}, lambda {dl:.1e}; 4-probe n(w) off by {n_probe / n_exact - 1:+.1%}")
        K_train = kernel(m).detach().clone()
        m.eval()
        K_eval = (m.expand_probe_filter() if isinstance(m, R3PointConv)
                  else (m.filter if hasattr(m, "filter") else m.matrix)).detach()
        m.train()
        d_ev = float((K_eval.reshape(-1) - K_train.reshape(-1)).norm() / K_train.norm())
        check(d_ev < 1e-5, "7. eval mode: the same tied kernel", f"{d_ev:.1e}")
        with torch.no_grad():
            w_save = m.weights.detach().clone()
            m.weights.zero_()
        m.zero_grad()
        kernel(m).square().sum().backward()
        g0 = m.weights.grad
        check(g0 is not None and bool(torch.isfinite(g0).all()), "8. zero weights: finite gradients")
        with torch.no_grad():
            m.weights.copy_(w_save)
        tb.TIED_BREAKING = tb_save
        m.zero_grad()
        kernel(m).square().sum().backward()
        g_w = m.weights.grad
        g_l = maps_of(m)[0]._leaf().grad
        check(g_w is not None and float(g_w.abs().sum()) > 0 and g_l is not None and float(g_l.abs().sum()) > 0,
              "5. gradients reach the weights and lambda")
        tb.TIED_BREAKING = None


def run_network():
    print("=== network (SteerablePointNet, O(3))")
    from networks.networks_point import SteerablePointNet
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator().manual_seed(0)
    pos = torch.randn(2 * 256, 3, generator=g)
    pos = (pos / pos.norm(dim=1, keepdim=True) * torch.rand(2 * 256, 1, generator=g)).to(dev)
    normal = torch.nn.functional.normalize(torch.randn(2 * 256, 3, generator=g), dim=1).to(dev)
    b = torch.arange(2).repeat_interleave(256).to(dev)
    outs = []
    for alpha in (None, 0.5):
        tb.TIED_BREAKING = alpha
        torch.manual_seed(5)
        net = SteerablePointNet(group="O3", n_classes=5, channels=2, learn_eq=True, L_in=2, L_out=4,
                                iteration=610 + (alpha is not None)).to(dev).eval()
        with torch.no_grad():
            outs.append(net(pos, normal, b, n_clouds=2))
        net.train()
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        loss = torch.nn.functional.cross_entropy(net(pos, normal, b, n_clouds=2), torch.tensor([0, 1], device=dev))
        opt.zero_grad()
        loss.backward()
        opt.step()
        check(bool(torch.isfinite(loss)), f"6. training step ({'tied' if alpha else 'untied'})", f"loss {float(loss):.3f}")
    d = float((outs[0] - outs[1]).abs().max() / outs[0].abs().max())
    check(d < 1e-4, "6. at the uniform start tying changes nothing", f"{d:.1e}")
    tb.TIED_BREAKING = None


if __name__ == "__main__":
    run(True)
    run(False)
    bss.FUSE_LEARNABLE_BASIS = True
    run_network()
    print("ALL PASS" if OK[0] else "SOME FAILED")
    sys.exit(0 if OK[0] else 1)
