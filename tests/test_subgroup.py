"""Subgroup-constrained likelihoods (irreps_mapping.SUBGROUP). Port of benchmarks/test_subgroup.py.

1. the projector: symmetric, idempotent, keeps the uniform likelihood
2. layers with a random constrained likelihood stay exactly equivariant to the subgroup and break the rest
   (grid / square, SO(3) / O(3), fixed z axis / learnt axis, O(2) with a mirror subgroup)
3. gradients reach the unconstrained parameter and the learnt axis; fts_in stays in the subspace
4. a shared axis: one parameter per network (layer-id block of 100)
5. 2D rotation subgroups by the names the 2D scripts use (c4)
6. --eq_subgroup_layers N: only layers with index < N are constrained
7. --eq_axis_init data: a learnt axis starts at AXIS_INIT; util.data_axis
"""

import numpy as np
import pytest
import torch
from escnn.nn import FieldType, GeometricTensor
from scipy.spatial.transform import Rotation

import escnn2.kernels.irreps_mapping as im_mod
from escnn2 import gspaces as g2
from escnn2.kernels.irreps_mapping import IrrepsMapFourierBLact, _RECOMPUTE_FT
from escnn2.pointconv import R2PointConv, R3PointConv
from escnn2.r2convolution import R2Conv
from util import EQ_SUBGROUPS, data_axis
from _helpers import maps_of, point_equivariance_error, radius_graph

Z, X = np.array([0, 0, 1.0]), np.array([1.0, 0, 0])


def make_element(gs, flip, rotvec):
    G = gs.fibergroup
    if str(G).startswith("O"):
        return G.element((int(flip), np.asarray(rotvec, float)), param="EV")
    assert not flip
    return G.element(np.asarray(rotvec, float), param="EV")


def randomise(conv, scale=0.6, axis=None):
    with torch.no_grad():
        for m in maps_of(conv):
            leaf = m._leaf()
            leaf.add_(scale * torch.randn_like(leaf))
            if axis is not None:
                m.subgroup.axis_rotation.copy_(torch.as_tensor(axis))
            _RECOMPUTE_FT[m] = True


def constrained(subgroup, likelihood, build):
    im_mod.SUBGROUP, im_mod.LIKELIHOOD = subgroup, likelihood
    try:
        return build()
    finally:
        im_mod.SUBGROUP, im_mod.LIKELIHOOD = None, "grid"


@pytest.mark.parametrize("gname,mk,sg", [
    ("O3", g2.flipRot3dOnR3, (False, False, -1)), ("O3", g2.flipRot3dOnR3, ("cone", -1)),
    ("O3", g2.flipRot3dOnR3, (True, True, -1)), ("SO3", g2.rot3dOnR3, (False, -1))])
def test_projector(gname, mk, sg, lid):
    m = constrained((sg, False), "grid", lambda: IrrepsMapFourierBLact(lid(), mk().fibergroup, L=2, L_out=4))
    for which in ("in", "out"):
        P = m.subgroup.projector(which)
        assert float((P @ P - P).abs().max()) < 1e-6, f"P_{which} idempotent"
        assert float((P - P.T).abs().max()) < 1e-6, f"P_{which} symmetric"
    assert float((m.fts_in.detach() - m._leaf().detach()).abs().max()) < 1e-6, "uniform likelihood unchanged"


LAYER_CASES = [
    ("O3", g2.flipRot3dOnR3, (False, False, -1), "grid",
     [(0, 0.7 * Z), (0, 2.0 * Z)], [(0, 0.7 * X), (1, np.pi * X)]),
    ("O3", g2.flipRot3dOnR3, ("cone", -1), "square",
     [(0, 1.1 * Z), (1, np.pi * X), (1, np.pi * np.array([0.6, 0.8, 0]))], [(0, 0.7 * X), (1, np.pi * Z)]),
    ("O3", g2.flipRot3dOnR3, (True, True, -1), "square",
     [(0, 1.1 * Z), (0, np.pi * X), (1, np.zeros(3)), (1, np.pi * Z)], [(0, 0.7 * X)]),
    ("SO3", g2.rot3dOnR3, (False, -1), "grid", [(0, 0.9 * Z)], [(0, 0.9 * X)]),
]


@pytest.mark.parametrize("learn_axis", [False, True], ids=["z-axis", "learnt-axis"])
@pytest.mark.parametrize("gname,mk,sg,lik,inside,outside", LAYER_CASES,
                         ids=[f"{c[0]}-{c[2]}-{c[3]}" for c in LAYER_CASES])
def test_layers_equivariant_to_subgroup_only(gname, mk, sg, lik, inside, outside, learn_axis, lid):
    pos = torch.randn(60, 3)
    ei = radius_graph(pos, 1.2)
    gs = mk()
    in_t = FieldType(gs, [gs.trivial_repr, gs.basespace_action])
    out_t = FieldType(gs, [gs.trivial_repr, gs.basespace_action] * 2)
    conv = constrained((sg, learn_axis), lik, lambda: R3PointConv(in_t, out_t, width=1.0, n_rings=3, learnable_eq=True,
                                                                   layer_id=lid(), L=2, L_out=4))
    rv, n = None, Z
    if learn_axis:
        R = Rotation.from_rotvec([0.5, -0.9, 0.3])
        rv, n = R.as_rotvec(), R.apply(Z)
    randomise(conv, axis=rv)
    Rn = Rotation.align_vectors([n], [Z])[0] if learn_axis else Rotation.identity()

    def conj(f, v):   # the element (f, v) of the z-axis subgroup, moved to axis n
        return f, (Rn * Rotation.from_rotvec(v) * Rn.inv()).as_rotvec() if np.linalg.norm(v) > 0 else v

    x = torch.randn(len(pos), in_t.size)
    e_in = max(point_equivariance_error(conv, gs, make_element(gs, *conj(f, v)), pos, x, ei) for f, v in inside)
    e_out = min(point_equivariance_error(conv, gs, make_element(gs, *conj(f, v)), pos, x, ei) for f, v in outside)
    assert e_in < 1e-5, f"inside the subgroup: {e_in:.1e}"
    assert e_out > 1e-3, f"outside the subgroup: {e_out:.1e}"


@pytest.mark.parametrize("lik", ["grid", "square"])
def test_o2_mirror_subgroup(lik, lid):
    """A mirror subgroup is not normal: tells right- from left-invariance apart."""
    gs = g2.flipRot2dOnR2(-1)
    G = gs.fibergroup
    pos = torch.randn(60, 2)
    ei = radius_graph(pos, 1.2)
    in_t = FieldType(gs, [gs.trivial_repr, gs.irrep(1, 1)])
    out_t = FieldType(gs, [gs.trivial_repr, gs.irrep(1, 1), gs.irrep(1, 2)])
    conv = constrained(((0.0, 1), False), lik, lambda: R2PointConv(in_t, out_t, width=1.0, n_rings=3, learnable_eq=True,
                                                                    layer_id=lid(), L=2, L_out=4))
    randomise(conv)
    x = torch.randn(len(pos), in_t.size)
    assert point_equivariance_error(conv, gs, G.element((1, 0.0)), pos, x, ei) < 1e-5
    assert min(point_equivariance_error(conv, gs, G.element(e), pos, x, ei) for e in [(0, 0.8), (1, 0.8)]) > 1e-3


def test_gradients(lid):
    gs = g2.flipRot3dOnR3()
    in_t = FieldType(gs, [gs.trivial_repr, gs.basespace_action])
    conv = constrained(((False, False, -1), True), "square",
                       lambda: R3PointConv(in_t, in_t, width=1.0, n_rings=3, learnable_eq=True, layer_id=lid(), L=2, L_out=4))
    m = maps_of(conv)[0]
    randomise(conv)
    pos = torch.randn(40, 3)
    conv(GeometricTensor(torch.randn(40, in_t.size), in_t, pos), radius_graph(pos, 1.2)).tensor.square().sum().backward()
    params = m.likelihood_parameters()
    assert len(params) == 2, "the unconstrained coefficients and the axis"
    assert all(p.grad is not None and p.grad.abs().max() > 0 for p in params)
    assert _RECOMPUTE_FT[m], "backward marks the map dirty"
    names = {n for n, _ in conv.named_parameters()}
    assert any("original" in n for n in names) and any("axis_rotation" in n for n in names), \
        "both are parameters of the module (the optimiser sees them)"
    P = m.subgroup.projector("in").detach()
    f = m.fts_in.detach()
    assert float((P @ f - f).abs().max()) < 1e-6, "fts_in stays in the invariant subspace"


def test_shared_axis(lid):
    gs = g2.flipRot3dOnR3()
    in_t = FieldType(gs, [gs.trivial_repr, gs.basespace_action])
    base = lid()
    convs = constrained(((False, False, -1), "shared"), "square", lambda: [
        R3PointConv(in_t, in_t, width=1.0, n_rings=3, learnable_eq=True, layer_id=i, L=2, L_out=4)
        for i in (base + 1, base + 2, base + 101)])
    maps = [maps_of(c)[0] for c in convs]
    a = [m.subgroup.axis_rotation for m in maps]
    assert a[0] is a[1] and a[0] is not a[2], "one axis per network (layer-id block of 100)"
    net = torch.nn.ModuleList(convs[:2])
    assert sum(1 for n, _ in net.named_parameters() if "axis_rotation" in n) == 1, "one parameter of the network"
    R = Rotation.from_rotvec([0.5, -0.9, 0.3])
    for c in convs[:2]:
        randomise(c, axis=R.as_rotvec())
    pos = torch.randn(60, 3)
    ei = radius_graph(pos, 1.2)
    x = torch.randn(len(pos), in_t.size)
    Rn = Rotation.align_vectors([R.apply(Z)], [Z])[0]
    inside = make_element(gs, 0, (Rn * Rotation.from_rotvec([0, 0, 1.1]) * Rn.inv()).as_rotvec())
    outside = make_element(gs, 0, Rn.apply([0.8, 0, 0]))
    for c in convs[:2]:
        assert point_equivariance_error(c, gs, inside, pos, x, ei) < 1e-5
        assert point_equivariance_error(c, gs, outside, pos, x, ei) > 1e-3
    for _ in range(2):          # no update in between: the cached projector must not carry a freed graph
        y = convs[1](convs[0](GeometricTensor(x, in_t, pos), ei), ei).tensor
        y.square().sum().backward()
    P0 = maps[0].subgroup.projector("in").detach().clone()
    with torch.no_grad():
        a[0].add_(0.1)
    assert float((maps[0].subgroup.projector("in").detach() - P0).abs().max()) > 1e-3, \
        "an update of the axis changes the projector"


@pytest.fixture(params=["O2", "SO2"])
def c4_group(request):
    name = request.param
    gs = g2.flipRot2dOnR2(-1) if name == "O2" else g2.rot2dOnR2(-1)
    G = gs.fibergroup
    el = (lambda f, a: G.element((f, a))) if name == "O2" else (lambda f, a: G.element(a))
    irr = (lambda k: gs.irrep(1, k)) if name == "O2" else (lambda k: gs.irrep(k))
    in_t = FieldType(gs, [gs.trivial_repr, irr(1)])
    out_t = FieldType(gs, [gs.trivial_repr, irr(1), irr(2)])
    return name, gs, G, el, in_t, out_t, EQ_SUBGROUPS[name]["c4"]


@pytest.mark.parametrize("lik", ["grid", "square"])
def test_c4_point_conv(c4_group, lik, lid):
    """C4 is normal: the constraint keeps whole irreps (frequencies divisible by 4); the layer is exactly
    90/180/270-degree equivariant, not at 45 degrees or (O(2)) for mirrors."""
    name, gs, G, el, in_t, out_t, sg = c4_group
    pos = torch.randn(60, 2)
    ei = radius_graph(pos, 1.2)
    conv = constrained((sg, "z"), lik, lambda: R2PointConv(in_t, out_t, width=1.0, n_rings=3, learnable_eq=True,
                                                            layer_id=lid(), L=4, L_out=8))
    randomise(conv)
    m = maps_of(conv)[0]
    f, pos_c, kept = m.fts_in.detach(), 0, {}
    for i in m.in_irreps:
        p = G.irrep(*i)
        nps = p.size ** 2 // p.sum_of_squares_constituents
        kept[i] = float(f[pos_c:pos_c + nps].abs().max())
        pos_c += nps
    freq = (lambda i: i[-1]) if name == "O2" else (lambda i: i[0])
    assert all((v > 1e-3) == (freq(i) % 4 == 0) for i, v in kept.items() if not (name == "O2" and i == (1, 0))), kept
    q = np.pi / 2
    x = torch.randn(len(pos), in_t.size)
    inside = [(0, q), (0, 2 * q), (0, 3 * q)]
    outside = [(0, q / 2), (0, 0.5)] + ([(1, 0.0), (1, q)] if name == "O2" else [])
    assert max(point_equivariance_error(conv, gs, el(*e), pos, x, ei) for e in inside) < 1e-5
    assert min(point_equivariance_error(conv, gs, el(*e), pos, x, ei) for e in outside) > 1e-3


def test_c4_grid_conv(c4_group, lid):
    """The grid R2Conv of the 2D experiments: exactly 90-degree equivariant with c4, not without."""
    name, gs, G, el, in_t, out_t, sg = c4_group
    errs = {}
    for label, sub in (("c4", (sg, "z")), ("none", None)):
        conv = constrained(sub, "grid", lambda: R2Conv(in_t, out_t, kernel_size=7, padding=3, learnable_eq=True,
                                                        layer_id=lid(), L=4, L_out=8))
        randomise(conv)
        conv.eval()
        x = GeometricTensor(torch.randn(2, in_t.size, 21, 21), in_t)
        with torch.no_grad():
            g = el(0, np.pi / 2)
            y_gx = conv(x.transform(g)).tensor
            gy = conv(x).transform(g).tensor
        errs[label] = float((y_gx - gy).abs().max() / gy.abs().max())
    assert errs["c4"] < 1e-5 and errs["none"] > 1e-3, errs


def test_subgroup_layers(lid):
    """Only layers with index layer_id % 100 % 10 < N are constrained (point networks: layer + 100 * iteration;
    networks_cnn: channel * 10 + layer + 100 * iteration)."""
    G = g2.flipRot3dOnR3().fibergroup
    im_mod.SUBGROUP, im_mod.SUBGROUP_LAYERS = ((False, False, -1), "z"), 2
    base = lid()
    want = {base + 0: True, base + 1: True, base + 2: False, base + 3: False, base + 101: True, base + 113: False}
    maps = {i: IrrepsMapFourierBLact(i, G, L=2, L_out=4) for i in want}
    assert {i: m.subgroup is not None for i, m in maps.items()} == want


def test_axis_init():
    target = np.array([0.3, -0.5, 0.81])
    target /= np.linalg.norm(target)
    im_mod.AXIS_INIT = target
    ax = im_mod.LearntAxis(seed=5)
    got = Rotation.from_rotvec(ax.axis_rotation.detach().double().numpy()).apply(Z)
    assert np.abs(got - target).max() < 1e-6


class _Batch:      # a minimal point-cloud batch: pos (N, 3), batch (N,)
    def __init__(self, pos, batch):
        self.pos, self.batch = pos, batch


def _clouds(rng, n_clouds, iso=False):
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
    return _Batch(torch.as_tensor(np.concatenate(pos)), torch.as_tensor(np.concatenate(bat)))


def test_data_axis():
    rng = np.random.default_rng(0)
    axis, _, sep = data_axis([_clouds(rng, 64) for _ in range(8)])
    assert abs(abs(axis[2]) - 1) < 0.05 and sep > 0.05, "tilt-like rods: the axis is z"
    _, _, sep_iso = data_axis([_clouds(rng, 64, iso=True) for _ in range(8)])
    assert sep_iso < 0.05, "isotropic clouds: no distinguished axis"
