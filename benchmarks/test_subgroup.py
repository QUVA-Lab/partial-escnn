"""Subgroup-constrained likelihoods (escnn2.kernels.irreps_mapping.SUBGROUP).

    cd benchmarks
    python test_subgroup.py

1. the projector: symmetric, idempotent, keeps the uniform likelihood
2. layers: with a random (non-uniform) constrained likelihood a point convolution stays
   exactly equivariant to the subgroup's elements and breaks the others; grid and square
   normalisation, SO(3) and O(3), a fixed z axis and a learnt axis, and O(2) with a mirror
   subgroup (not normal: tells right- from left-invariance apart)
3. gradients reach the unconstrained parameter and the learnt axis, mark the map dirty
   and are listed by likelihood_parameters; the constrained fts_in stays in the subspace
4. a shared axis ("shared"): one parameter for every map of a network (layer ids in the same
   block of 100), a separate one for another network; both layers keep the moved subgroup;
   repeated backward passes without an update (warm-up) work with the cached projector, and an
   update changes it
5. 2D rotation subgroups by the names the 2D scripts use (--eq_subgroup c4, O(2) and SO(2)): only
   the frequencies divisible by 4 are learnt; point convolutions are exactly 90/180/270-degree
   equivariant but not at 45 degrees or (O(2)) for mirrors; the grid R2Conv is exactly
   90-degree equivariant, the same layer unconstrained is not
6. --eq_subgroup_layers N: only layers with index < N are constrained (both layer-id schemes)
7. --eq_axis_init data: a learnt axis starts at AXIS_INIT; util.data_axis finds z for tilt-like rods
   and no axis for isotropic clouds
"""

import os
import sys

import numpy as np
import torch
from scipy.spatial.transform import Rotation

import common  # noqa: F401  (sets up sys.path)
import escnn2.kernels.irreps_mapping as im_mod
from escnn.nn import FieldType, GeometricTensor
from escnn2 import gspaces as g2
from escnn2.kernels.irreps_mapping import IrrepsMapFourierBLact, _RECOMPUTE_FT
from escnn2.pointconv import R2PointConv, R3PointConv

_LID = [30000]


def lid():
    _LID[0] += 10
    return _LID[0]


class Checker:
    def __init__(self):
        self.ok = True

    def __call__(self, cond, label, detail=""):
        print(f"  [{'PASS' if cond else 'FAIL'}] {label}{': ' + detail if detail else ''}")
        self.ok &= bool(cond)


def make_element(gs, flip, rotvec):
    G = gs.fibergroup
    if hasattr(G, "inversion") or str(G).startswith("O"):
        return G.element((int(flip), np.asarray(rotvec, float)), param="EV")
    assert not flip
    return G.element(np.asarray(rotvec, float), param="EV")


def equivariance_error(conv, gs, g, pos, x, ei):
    in_t, out_t = conv.in_type, conv.out_type
    M = torch.as_tensor(gs.basespace_action(g), dtype=pos.dtype)
    y = conv(GeometricTensor(x, in_t, pos), ei).tensor
    xg = x @ torch.as_tensor(in_t.representation(g), dtype=x.dtype).T
    yg = conv(GeometricTensor(xg, in_t, pos @ M.T), ei).tensor
    ref = y @ torch.as_tensor(out_t.representation(g), dtype=y.dtype).T
    return float((yg - ref).abs().max() / ref.abs().max())


def randomise(conv, scale=0.6, axis=None):
    with torch.no_grad():
        for m in conv.modules():
            if isinstance(m, IrrepsMapFourierBLact):
                leaf = m._leaf()
                leaf.add_(scale * torch.randn_like(leaf))
                if axis is not None:
                    m.subgroup.axis_rotation.copy_(torch.as_tensor(axis))
                _RECOMPUTE_FT[m] = True


def test_projector(chk):
    print("1. projector")
    for gname, mk, sg in [("O3", g2.flipRot3dOnR3, (False, False, -1)), ("O3", g2.flipRot3dOnR3, ("cone", -1)),
                          ("O3", g2.flipRot3dOnR3, (True, True, -1)), ("SO3", g2.rot3dOnR3, (False, -1))]:
        G = mk().fibergroup
        im_mod.SUBGROUP = (sg, False)
        m = IrrepsMapFourierBLact(lid(), G, L=2, L_out=4)
        im_mod.SUBGROUP = None
        for which in ("in", "out"):
            P = m.subgroup.projector(which)
            e1 = float((P @ P - P).abs().max())
            e2 = float((P - P.T).abs().max())
            chk(e1 < 1e-6 and e2 < 1e-6, f"{gname} {sg} P_{which} idempotent, symmetric", f"{e1:.1e}, {e2:.1e}, rank {int(round(float(torch.trace(P))))}/{P.shape[0]}")
        u = m.fts_in.detach()
        chk(float((u - m._leaf().detach()).abs().max()) < 1e-6, f"{gname} {sg} uniform likelihood unchanged")


def test_layers(chk):
    print("2. layers: equivariant to the subgroup, not beyond")
    torch.manual_seed(0)
    pos = torch.randn(60, 3)
    ei = torch.nonzero(torch.cdist(pos, pos) < 1.2).T.contiguous()
    z, x_ax = np.array([0, 0, 1.0]), np.array([1.0, 0, 0])
    cases = [
        ("O3", g2.flipRot3dOnR3, (False, False, -1), "grid",
         [(0, 0.7 * z), (0, 2.0 * z)], [(0, 0.7 * x_ax), (1, np.pi * x_ax)]),
        ("O3", g2.flipRot3dOnR3, ("cone", -1), "square",
         [(0, 1.1 * z), (1, np.pi * x_ax), (1, np.pi * np.array([0.6, 0.8, 0]))], [(0, 0.7 * x_ax), (1, np.pi * z)]),
        ("O3", g2.flipRot3dOnR3, (True, True, -1), "square",
         [(0, 1.1 * z), (0, np.pi * x_ax), (1, np.zeros(3)), (1, np.pi * z)], [(0, 0.7 * x_ax)]),
        ("SO3", g2.rot3dOnR3, (False, -1), "grid", [(0, 0.9 * z)], [(0, 0.9 * x_ax)]),
    ]
    for gname, mk, sg, lik, inside, outside in cases:
        for learn_axis in (False, True):
            gs = mk()
            G = gs.fibergroup
            im_mod.SUBGROUP, im_mod.LIKELIHOOD = (sg, learn_axis), lik
            in_t = FieldType(gs, [gs.trivial_repr, gs.basespace_action])
            out_t = FieldType(gs, [gs.trivial_repr, gs.basespace_action] * 2)
            conv = R3PointConv(in_t, out_t, width=1.0, n_rings=3, learnable_eq=True, layer_id=lid(), L=2, L_out=4)
            im_mod.SUBGROUP, im_mod.LIKELIHOOD = None, "grid"
            rv = None
            n = z
            if learn_axis:
                R = Rotation.from_rotvec([0.5, -0.9, 0.3])
                rv, n = R.as_rotvec(), R.apply(z)
            randomise(conv, axis=rv)
            Rn = Rotation.align_vectors([n], [z])[0] if learn_axis else Rotation.identity()

            def conj(f, v):   # the element (f, v) of the z-axis subgroup, moved to axis n
                return f, (Rn * Rotation.from_rotvec(v) * Rn.inv()).as_rotvec() if np.linalg.norm(v) > 0 else v

            x = torch.randn(len(pos), in_t.size)
            e_in = max(equivariance_error(conv, gs, make_element(gs, *conj(f, v)), pos, x, ei) for f, v in inside)
            e_out = min(equivariance_error(conv, gs, make_element(gs, *conj(f, v)), pos, x, ei) for f, v in outside)
            tag = f"{gname} {str(sg):18s} {lik:6s} {'learnt axis' if learn_axis else 'z axis     '}"
            chk(e_in < 1e-5 and e_out > 1e-3, tag, f"max err inside {e_in:.1e}, min err outside {e_out:.1e}")


def test_layers_2d(chk):
    gs = g2.flipRot2dOnR2(-1)
    G = gs.fibergroup
    torch.manual_seed(1)
    pos = torch.randn(60, 2)
    ei = torch.nonzero(torch.cdist(pos, pos) < 1.2).T.contiguous()
    for lik in ("grid", "square"):
        im_mod.SUBGROUP, im_mod.LIKELIHOOD = ((0.0, 1), False), lik      # the mirror across the x axis
        in_t = FieldType(gs, [gs.trivial_repr, gs.irrep(1, 1)])
        out_t = FieldType(gs, [gs.trivial_repr, gs.irrep(1, 1), gs.irrep(1, 2)])
        conv = R2PointConv(in_t, out_t, width=1.0, n_rings=3, learnable_eq=True, layer_id=lid(), L=2, L_out=4)
        im_mod.SUBGROUP, im_mod.LIKELIHOOD = None, "grid"
        randomise(conv)
        x = torch.randn(len(pos), in_t.size)
        e_in = equivariance_error(conv, gs, G.element((1, 0.0)), pos, x, ei)
        e_out = min(equivariance_error(conv, gs, G.element(e), pos, x, ei) for e in [(0, 0.8), (1, 0.8)])
        chk(e_in < 1e-5 and e_out > 1e-3, f"O2 mirror subgroup {lik:6s}", f"err inside {e_in:.1e}, min err outside {e_out:.1e}")


def test_gradients(chk):
    print("3. gradients")
    gs = g2.flipRot3dOnR3()
    im_mod.SUBGROUP, im_mod.LIKELIHOOD = ((False, False, -1), True), "square"
    in_t = FieldType(gs, [gs.trivial_repr, gs.basespace_action])
    conv = R3PointConv(in_t, in_t, width=1.0, n_rings=3, learnable_eq=True, layer_id=lid(), L=2, L_out=4)
    im_mod.SUBGROUP, im_mod.LIKELIHOOD = None, "grid"
    m = next(mm for mm in conv.modules() if isinstance(mm, IrrepsMapFourierBLact))
    randomise(conv)
    pos = torch.randn(40, 3)
    ei = torch.nonzero(torch.cdist(pos, pos) < 1.2).T.contiguous()
    conv(GeometricTensor(torch.randn(40, in_t.size), in_t, pos), ei).tensor.square().sum().backward()
    params = m.likelihood_parameters()
    chk(len(params) == 2 and all(p.grad is not None and p.grad.abs().max() > 0 for p in params),
        "gradient on the unconstrained coefficients and the axis", str([tuple(p.shape) for p in params]))
    chk(_RECOMPUTE_FT[m], "backward marks the map dirty")
    names = {n for n, _ in conv.named_parameters()}
    chk(any("original" in n for n in names) and any("axis_rotation" in n for n in names),
        "both are parameters of the module (optimiser sees them)")
    P = m.subgroup.projector("in").detach()
    f = m.fts_in.detach()
    chk(float((P @ f - f).abs().max()) < 1e-6, "fts_in stays in the invariant subspace")


def test_shared(chk):
    print("4. shared axis")
    gs = g2.flipRot3dOnR3()
    in_t = FieldType(gs, [gs.trivial_repr, gs.basespace_action])
    im_mod.SUBGROUP, im_mod.LIKELIHOOD = ((False, False, -1), "shared"), "square"
    convs = [R3PointConv(in_t, in_t, width=1.0, n_rings=3, learnable_eq=True, layer_id=i, L=2, L_out=4)
             for i in (77001, 77002, 77101)]
    im_mod.SUBGROUP, im_mod.LIKELIHOOD = None, "grid"
    maps = [next(mm for mm in c.modules() if isinstance(mm, IrrepsMapFourierBLact)) for c in convs]
    a = [m.subgroup.axis_rotation for m in maps]
    chk(a[0] is a[1] and a[0] is not a[2], "one axis per network (layer-id block of 100)")
    net = torch.nn.ModuleList(convs[:2])
    n_axis = sum(1 for n, _ in net.named_parameters() if "axis_rotation" in n)
    chk(n_axis == 1, "the shared axis is one parameter of the network", f"{n_axis}")
    R = Rotation.from_rotvec([0.5, -0.9, 0.3])
    for c in convs[:2]:
        randomise(c, axis=R.as_rotvec())
    torch.manual_seed(2)
    pos = torch.randn(60, 3)
    ei = torch.nonzero(torch.cdist(pos, pos) < 1.2).T.contiguous()
    x = torch.randn(len(pos), in_t.size)
    Rn = Rotation.align_vectors([R.apply([0, 0, 1.0])], [[0, 0, 1.0]])[0]
    inside = make_element(gs, 0, (Rn * Rotation.from_rotvec([0, 0, 1.1]) * Rn.inv()).as_rotvec())
    outside = make_element(gs, 0, Rn.apply([0.8, 0, 0]))
    errs = [(equivariance_error(c, gs, inside, pos, x, ei), equivariance_error(c, gs, outside, pos, x, ei)) for c in convs[:2]]
    chk(all(e_in < 1e-5 and e_out > 1e-3 for e_in, e_out in errs), "both layers keep the moved subgroup",
        ", ".join(f"{e_in:.1e} / {e_out:.1e}" for e_in, e_out in errs))
    try:
        for _ in range(2):          # no update in between: the cached projector must not carry a freed graph
            y = convs[1](convs[0](GeometricTensor(x, in_t, pos), ei), ei).tensor
            y.square().sum().backward()
        ok = True
    except RuntimeError as e:
        ok = False
        print("   ", e)
    chk(ok, "two backward passes without an update")
    P0 = maps[0].subgroup.projector("in").detach().clone()
    with torch.no_grad():
        a[0].add_(0.1)
    P1 = maps[0].subgroup.projector("in").detach()
    chk(float((P1 - P0).abs().max()) > 1e-3, "an update of the axis changes the projector")


def test_rotation_subgroups_2d(chk):
    """C4 (90-degree rotations) in O(2) and SO(2), by the util.EQ_SUBGROUPS names the 2D scripts
    use (--eq_subgroup c4): a normal subgroup, so the constraint keeps whole irreps (the
    frequencies divisible by 4) and the layers stay exactly 90-degree equivariant while 45
    degrees, other angles and (O(2)) the mirrors remain learnable. Point convolutions (any angle
    is exact) and the grid R2Conv of the 2D experiments (90 degrees is exact on the pixel grid)."""
    print("5. 2D rotation subgroups (c4)")
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments"))
    from util import EQ_SUBGROUPS
    from escnn2.r2convolution import R2Conv
    torch.manual_seed(2)
    pos = torch.randn(60, 2)
    ei = torch.nonzero(torch.cdist(pos, pos) < 1.2).T.contiguous()
    q = np.pi / 2
    for gname, gs in (("O2", g2.flipRot2dOnR2(-1)), ("SO2", g2.rot2dOnR2(-1))):
        G = gs.fibergroup
        el = (lambda f, a: G.element((f, a))) if gname == "O2" else (lambda f, a: G.element(a))
        sg = EQ_SUBGROUPS[gname]["c4"]
        irr = (lambda k: gs.irrep(1, k)) if gname == "O2" else (lambda k: gs.irrep(k))
        in_t = FieldType(gs, [gs.trivial_repr, irr(1)])
        out_t = FieldType(gs, [gs.trivial_repr, irr(1), irr(2)])
        for lik in ("grid", "square"):
            im_mod.SUBGROUP, im_mod.LIKELIHOOD = (sg, "z"), lik
            conv = R2PointConv(in_t, out_t, width=1.0, n_rings=3, learnable_eq=True, layer_id=lid(), L=4, L_out=8)
            im_mod.SUBGROUP, im_mod.LIKELIHOOD = None, "grid"
            randomise(conv)
            m = next(mm for mm in conv.modules() if isinstance(mm, IrrepsMapFourierBLact))
            f, pos_c, kept = m.fts_in.detach(), 0, {}
            for i in m.in_irreps:
                p = G.irrep(*i)
                nps = p.size ** 2 // p.sum_of_squares_constituents
                kept[i] = float(f[pos_c:pos_c + nps].abs().max())
                pos_c += nps
            freq = (lambda i: i[-1]) if gname == "O2" else (lambda i: i[0])
            whole = all((v > 1e-3) == (freq(i) % 4 == 0) for i, v in kept.items() if not (gname == "O2" and i == (1, 0)))
            chk(whole, f"{gname} c4 {lik:6s}: exactly the frequencies divisible by 4 are learnt",
                " ".join(f"{i}:{v:.1e}" for i, v in kept.items()))
            x = torch.randn(len(pos), in_t.size)
            inside = [(0, q), (0, 2 * q), (0, 3 * q)]
            outside = [(0, q / 2), (0, 0.5)] + ([(1, 0.0), (1, q)] if gname == "O2" else [])
            e_in = max(equivariance_error(conv, gs, el(*e), pos, x, ei) for e in inside)
            e_out = min(equivariance_error(conv, gs, el(*e), pos, x, ei) for e in outside)
            chk(e_in < 1e-5 and e_out > 1e-3, f"{gname} c4 {lik:6s}: point conv 90/180/270 exact, 45 deg / mirrors not",
                f"max err inside {e_in:.1e}, min err outside {e_out:.1e}")

        # the grid convolution of the 2D experiments, against the same layer without the constraint
        errs = {}
        for name, sub in (("c4", (sg, "z")), ("none", None)):
            im_mod.SUBGROUP = sub
            conv = R2Conv(in_t, out_t, kernel_size=7, padding=3, learnable_eq=True, layer_id=lid(), L=4, L_out=8)
            im_mod.SUBGROUP = None
            randomise(conv)
            conv.eval()
            x = GeometricTensor(torch.randn(2, in_t.size, 21, 21), in_t)
            with torch.no_grad():
                g = el(0, q)
                y_gx = conv(x.transform(g)).tensor
                gy = conv(x).transform(g).tensor
            errs[name] = float((y_gx - gy).abs().max() / gy.abs().max())
        chk(errs["c4"] < 1e-5 and errs["none"] > 1e-3, f"{gname} c4: grid R2Conv exactly 90-degree equivariant",
            f"err {errs['c4']:.1e} (unconstrained: {errs['none']:.1e})")


def test_layer_range(chk):
    """SUBGROUP_LAYERS: only the first N layers are constrained (layer index layer_id % 100 % 10:
    point networks layer + 100 * iteration, networks_cnn channel * 10 + layer + 100 * iteration)."""
    print("6. subgroup on the first N layers only (--eq_subgroup_layers)")
    gs = g2.flipRot3dOnR3()
    G = gs.fibergroup
    im_mod.SUBGROUP, im_mod.SUBGROUP_LAYERS = ((False, False, -1), "z"), 2
    try:
        base = 70000
        ids = {base + 0: True, base + 1: True, base + 2: False, base + 3: False,   # point networks
               base + 101: True, base + 113: False}                              # networks_cnn, channel 0 / 1
        maps = {i: IrrepsMapFourierBLact(i, G, L=2, L_out=4) for i in ids}
    finally:
        im_mod.SUBGROUP, im_mod.SUBGROUP_LAYERS = None, None
    ok = all((maps[i].subgroup is not None) == want for i, want in ids.items())
    chk(ok, "constrained exactly the layers with index < 2",
        " ".join(f"{i - base}:{'K' if maps[i].subgroup is not None else '-'}" for i in ids))


def test_axis_init(chk):
    """AXIS_INIT / util.data_axis (--eq_axis_init data): a learnt axis starts at the data's
    distinguished principal axis; isotropic data singles out none."""
    print("7. learnt axis initialised from the data (--eq_axis_init data)")
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments"))
    from util import data_axis
    target = np.array([0.3, -0.5, 0.81])
    target /= np.linalg.norm(target)
    im_mod.AXIS_INIT = target
    try:
        ax = im_mod.LearntAxis(seed=5)
    finally:
        im_mod.AXIS_INIT = None
    got = Rotation.from_rotvec(ax.axis_rotation.detach().double().numpy()).apply([0, 0, 1.0])
    chk(np.abs(got - target).max() < 1e-6, "LearntAxis starts at AXIS_INIT", f"{np.round(got, 4).tolist()}")

    class B:      # a minimal batch: pos (N, 3), batch (N,)
        def __init__(self, pos, batch):
            self.pos, self.batch = pos, batch

    rng = np.random.default_rng(0)

    def rods(n_clouds, iso=False):
        pos, bat = [], []
        for c in range(n_clouds):
            if iso:
                p = rng.normal(size=(64, 3))
            else:           # tilt-like: a rod at elevation 0 / 45 / 90 degrees, random azimuth
                el, az = np.deg2rad(rng.choice([0, 45, 90])), rng.uniform(0, 2 * np.pi)
                a = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
                p = rng.uniform(-1, 1, (64, 1)) * a + 0.05 * rng.normal(size=(64, 3))
            pos.append(p)
            bat.append(np.full(64, c))
        return B(torch.as_tensor(np.concatenate(pos)), torch.as_tensor(np.concatenate(bat)))

    axis, ev, sep = data_axis([rods(64) for _ in range(8)])
    chk(abs(abs(axis[2]) - 1) < 0.05 and sep > 0.05, "tilt-like rods: the axis is z",
        f"axis {np.round(axis, 3).tolist()}, separation {sep:.3f}")
    _, _, sep_iso = data_axis([rods(64, iso=True) for _ in range(8)])
    chk(sep_iso < 0.05, "isotropic clouds: no distinguished axis", f"separation {sep_iso:.3f}")


if __name__ == "__main__":
    chk = Checker()
    test_projector(chk)
    test_layers(chk)
    test_layers_2d(chk)
    test_gradients(chk)
    test_shared(chk)
    test_rotation_subgroups_2d(chk)
    test_layer_range(chk)
    test_axis_init(chk)
    print("ALL PASS" if chk.ok else "SOME FAILED")
    sys.exit(0 if chk.ok else 1)
