"""The likelihood normalisations (irreps_mapping.LIKELIHOOD). Port of benchmarks/test_likelihood.py.

1. every mode is exactly uniform at initialisation
2. the likelihood the layer uses (A_out @ fts_out) on independent Haar points, for a peaked λ
3. the factors "smoothed" applies equal the measured convolution with the de la Vallée Poussin kernel
4. "square" reproduces f² / E[f²] exactly for L_out ≥ 2L
5. gradients reach fts_in; KL and alignment terms are finite
6. a learnable R3PointConv is equivariant at initialisation in every mode and trains
7. "square" on SO(2) / O(2)
8. "sos" on O(3)
9. in every mode the layer actually uses the likelihood
"""

import numpy as np
import pytest
import torch
from escnn import gspaces as egs
from escnn import nn
from escnn.group import o2_group, o3_group, so2_group
from scipy.spatial.transform import Rotation

import escnn2.kernels.irreps_mapping as im_mod
from escnn2 import gspaces
from escnn2.basissampler_singleblock import SingleBlockBasisSampler
from escnn2.kernels.fouriernonliniearity import InvFourier, sampling_matrix_so3
from escnn2.pointconv import R3PointConv
from _helpers import new_layer_id, refresh

G = o3_group()
MODES = ["grid", "quadrature", "smoothed", "square"]
# A peaked likelihood from a ModelNet40 run, when available (else a random one of similar peakedness).
PEAKED_RUN = "/gpfs/work3/1/hpmlprjs/partial_escnn/runs/mn40_learnO3_s0.pt"


def make(mode, L=2, L_out=4, group=G):
    im_mod.LIKELIHOOD = mode
    try:
        return im_mod.IrrepsMapFourierBLact(new_layer_id(), group, L=L, L_out=L_out)
    finally:
        im_mod.LIKELIHOOD = "grid"


@pytest.fixture(scope="module")
def haar():
    """Independent evaluation points (not the quadrature points) and the sampling matrix per band limit."""
    n = 100_000
    rv = Rotation.random(n, random_state=123).as_rotvec()
    fl = np.random.default_rng(123).integers(0, 2, n)
    cache = {}

    def basis(L):
        if L not in cache:
            cache[L] = torch.from_numpy(sampling_matrix_so3(G, G.bl_irreps(L), rv, fl))
        return cache[L]

    basis.rv, basis.fl = rv, fl
    return basis


@pytest.mark.parametrize("mode", MODES)
def test_uniform_at_init(mode):
    out = refresh(make(mode)).detach().double()
    e0 = torch.zeros_like(out)
    e0[0] = 1
    assert float((out - e0).abs().max()) < 1e-5


@pytest.mark.slow
@pytest.mark.parametrize("L_out", [2, 4])
@pytest.mark.parametrize("mode", ["quadrature", "smoothed"])
def test_used_likelihood_is_a_density(mode, L_out, haar):
    try:
        lik = torch.load(PEAKED_RUN, weights_only=False)["likelihoods"]
        f_peak = lik[sorted(lik)[-1]]["fts_in"].double()
    except FileNotFoundError:
        f_peak = torch.from_numpy(np.random.default_rng(0).normal(0, 1.5, 70))
    m = make(mode, 2, L_out)
    with torch.no_grad():
        m.fts_in.copy_(f_peak.float())
    fo = refresh(m).detach().double()
    eff = (haar(L_out) @ fo).numpy()
    # mass exactly 1 by construction; the Monte Carlo evaluation has ~1% error for a peaked function
    assert abs(float(fo[0]) - 1) < 1e-5
    assert abs(eff.mean() - 1) < 0.015
    if mode == "smoothed":
        assert eff.min() > -1e-3


def test_smoothing_factors(haar):
    L_out = 4
    m = make("smoothed", 2, L_out)
    sig = m.activation.scales.double().numpy()
    irr = G.bl_irreps(L_out)
    offs = np.cumsum([0] + [G.irrep(*i).size ** 2 for i in irr])
    rot_only = haar.fl == 0
    rots = Rotation.from_rotvec(haar.rv[rot_only])
    A_rot = haar(L_out).numpy()[rot_only]
    theta = np.linspace(0, np.pi, 20001)
    w = (1 - np.cos(theta)) / np.pi
    c = 1 / np.trapz(np.cos(theta / 2) ** (2 * L_out) * w, theta)
    Ks = [c * np.cos(np.linalg.norm((rots.inv() * rots[j]).as_rotvec(), axis=1) / 2) ** (2 * L_out) for j in range(8)]
    worst = 0.0
    for l in range(4):
        col = offs[list(irr).index((0, l))] + 1
        u = A_rot[:, col]
        est = np.median([np.mean(u * K) / u[j] for j, K in enumerate(Ks) if abs(u[j]) > 0.3])
        worst = max(worst, abs(est - sig[col]))
    assert worst < 0.02, f"max |measured - applied| = {worst:.4f}"


@pytest.mark.parametrize("L,L_out", [(1, 2), (2, 4)])
def test_square_exact(L, L_out, haar):
    m = make("square", L, L_out)
    f = torch.from_numpy(np.random.default_rng(2).normal(0, 0.7, m.fts_in.numel()))
    f[0] = 1.0
    with torch.no_grad():
        m.fts_in.copy_(f.float())
    eff = (haar(L_out) @ refresh(m).detach().double()).numpy()
    fv = (haar(L) @ f).numpy()
    target = fv ** 2 / np.mean(fv ** 2)
    assert np.abs(eff - target).max() / target.max() < 1e-2
    assert eff.min() > -1e-3


@pytest.mark.parametrize("mode", MODES)
def test_gradients_kl_alignment(mode):
    m = make(mode)
    with torch.no_grad():
        m.fts_in.add_(torch.from_numpy(np.random.default_rng(3).normal(0, 0.3, m.fts_in.numel())).float())
    out = refresh(m)
    kl = m.kl_divergence(None)
    ((out[1:] ** 2).sum() + kl + m.shift_loss.sum()).backward()
    g = m.fts_in.grad
    assert g is not None and torch.isfinite(g).all() and float(g.abs().max()) > 0
    assert torch.isfinite(kl) and float(kl) >= -1e-6


@pytest.fixture(scope="module")
def point_types():
    gs = gspaces.flipRot3dOnR3()
    t_in = nn.FieldType(gs, [gs.trivial_repr, G.standard_representation()])
    t_out = nn.FieldType(gs, [G.standard_representation()] * 2)
    return t_in, t_out


def point_conv(mode, point_types):
    t_in, t_out = point_types
    im_mod.LIKELIHOOD = mode
    try:
        return R3PointConv(t_in, t_out, learnable_eq=True, layer_id=new_layer_id(), L=2, L_out=4,
                           rings=[0.0, 0.5, 1.0], sigma=0.3, frequencies_cutoff=lambda r: 2 * r)
    finally:
        im_mod.LIKELIHOOD = "grid"


@pytest.mark.parametrize("mode", MODES)
def test_point_conv_equivariant_at_init_and_trains(mode, point_types):
    t_in, _ = point_types
    conv = point_conv(mode, point_types)
    conv.eval()
    errs = conv.check_equivariance(atol=1e-4, rtol=1e-4)
    assert (max(float(np.max(x[1])) for x in errs) if errs else 0.0) < 1e-3
    conv.train()
    x, pos = torch.randn(64, t_in.size), torch.randn(64, 3)
    ei = torch.stack([torch.randint(64, (400,)), torch.randint(64, (400,))])
    y = conv(nn.GeometricTensor(x, t_in, pos), ei, edge_delta=(pos[ei[0]] - pos[ei[1]]) / 3)
    y.tensor.square().mean().backward()
    ims = [mm for mm in conv.modules() if isinstance(mm, im_mod.IrrepsMapFourierBLact)]
    assert ims and all(mm.fts_in.grad is not None for mm in ims)


@pytest.mark.parametrize("make_group", [so2_group, o2_group], ids=["SO2", "O2"])
def test_square_2d(make_group):
    G2 = make_group()
    m = make("square", 2, 4, G2)
    out0 = refresh(m).detach().double()
    f = torch.from_numpy(np.random.default_rng(4).normal(0, 0.7, m.fts_in.numel())).float()
    f[0] = 1
    with torch.no_grad():
        m.fts_in.copy_(f)
    out = refresh(m).detach().double()
    so2 = type(G2).__name__ == "SO2"
    els = [G2.element(t) if so2 else G2.element((k, t)) for t in np.linspace(0, 2 * np.pi, 300, endpoint=False)
           for k in ([0] if so2 else [0, 1])]
    act = egs.no_base_space(G2)
    fv = (InvFourier(act, channels=1, irreps=m.in_irreps, grid=els).A.double() @ f.double()).numpy()
    eff = (InvFourier(act, channels=1, irreps=m.out_irreps, grid=els).A.double() @ out).numpy()
    target = fv ** 2 / np.mean(fv ** 2)
    assert float(out0[1:].abs().max()) < 1e-5, "uniform at init"
    assert np.abs(eff - target).max() / target.max() < 1e-4, "exactly f^2 / E[f^2]"
    assert eff.min() > -1e-4


def test_sos(haar):
    m = make("sos", 2, 4)
    out0 = refresh(m).detach().double()
    with torch.no_grad():
        m.fts_in.add_(0.3 * torch.randn_like(m.fts_in))
        m.activation.extra.add_(0.3 * torch.randn_like(m.activation.extra))
    out = refresh(m)
    eff = (haar(4) @ out.detach().double()).numpy()
    (out[1:] ** 2).sum().add(m.kl_divergence(None)).backward()
    ge = m.activation.extra.grad
    assert float(out0[1:].abs().max()) < 1e-3, "near uniform at init"
    assert eff.min() > -1e-3, "non-negative"
    assert ge is not None and float(ge.abs().max()) > 0, "gradients reach the extra functions"
    assert im_mod._RECOMPUTE_FT[m], "backward marks the map dirty"


@pytest.mark.parametrize("mode", MODES + ["sos"])
def test_layer_uses_the_likelihood(mode, point_types):
    """No basis element is switched off (zero norm) at construction, and a non-uniform λ changes the filter."""
    conv = point_conv(mode, point_types)
    samplers = [mm for mm in conv.modules() if isinstance(mm, SingleBlockBasisSampler)]
    zeros = sum(int((sm.norms.flatten() == 0).sum()) for sm in samplers)
    im = samplers[0]._irrepmaps[0]
    with torch.no_grad():
        D0 = conv.basissampler.expand_on_probe(conv.weights).clone()
        torch.manual_seed(0)
        im.fts_in.add_(0.6 * torch.randn_like(im.fts_in))
        if mode == "sos":
            im.activation.extra.add_(0.6 * torch.randn_like(im.activation.extra))
        im_mod._RECOMPUTE_FT[im] = True
        D1 = conv.basissampler.expand_on_probe(conv.weights)
    assert zeros == 0
    assert float((D1 - D0).norm() / D0.norm()) > 0.1
