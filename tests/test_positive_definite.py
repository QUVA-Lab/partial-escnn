"""Positive-definite likelihoods (irreps_mapping.POSITIVE_DEFINITE, CLI --pd).
Port of benchmarks/test_positive_definite.py.

For O(3), SO(3), O(2) and SO(2), "grid" and "square":
1. after a refresh every Fourier block of the parametrised function is symmetric PSD; the projection is idempotent
2. its maximum is at the identity and Krein's inequality holds; so is the maximum of the layer's λ
3. at construction λ is exactly uniform
4. gradients reach fts_in and mark the map dirty
5. from the uniform start Adam fits a non-uniform PD target (regression test for the B Bᵀ factorisation)
6. a learnable R3PointConv with PD likelihoods trains and keeps every mode at the identity
"""

import numpy as np
import pytest
import torch
from escnn import gspaces
from escnn.group import o2_group, o3_group, so2_group, so3_group
from escnn.nn import FieldType, GeometricTensor
from scipy.spatial.transform import Rotation

import escnn2.kernels.irreps_mapping as imm
from escnn2 import gspaces as g2
from escnn2.kernels.fouriernonliniearity import InvFourier, sampling_matrix_so3
from escnn2.pointconv import R3PointConv
from _helpers import maps_of, new_layer_id, refresh

GROUPS = {"O3": (o3_group, 2, 4), "SO3": (so3_group, 2, 4), "O2": (o2_group, 3, 6), "SO2": (so2_group, 3, 6)}


def elements(G, n, seed):
    """n random elements, the identity first; for SO(3)/O(3) also the raw (rotvecs, flips)."""
    rng = np.random.default_rng(seed)
    if isinstance(G, (imm.SO3, imm.O3)):
        rv = np.concatenate([np.zeros((1, 3)), Rotation.random(n - 1, random_state=seed).as_rotvec()])
        fl = np.concatenate([[0], rng.integers(0, 2, n - 1)]) if isinstance(G, imm.O3) else None
        els = [G.element((int(f), v), param="EV") if fl is not None else G.element(v, param="EV")
               for f, v in zip(fl if fl is not None else [0] * n, rv)]
        return els, (rv, fl)
    a = np.concatenate([[0.0], rng.uniform(0, 2 * np.pi, n - 1)])
    if isinstance(G, imm.SO2):
        return [G.element(x) for x in a], None
    fl = np.concatenate([[0], rng.integers(0, 2, n - 1)])
    return [G.element((int(f), x)) for f, x in zip(fl, a)], None


def sampling(G, irreps, els, raw):
    if raw is not None:
        rv, fl = raw
        return torch.from_numpy(sampling_matrix_so3(G, irreps, rv, fl))
    return InvFourier(gspaces.no_base_space(G), channels=1, irreps=irreps, grid=els).A.double()


def blocks(G, irreps, c):
    W = imm._fourier_block_maps(G, irreps)
    out, pos = [], 0
    for irr in irreps:
        psi = G.irrep(*irr)
        n = psi.size ** 2 // psi.sum_of_squares_constituents
        out.append((psi, (W[psi.id] @ c[pos:pos + n]).reshape(psi.size, psi.size)))
        pos += n
    return out


def new_map(G, likelihood, L, L_out):
    imm.LIKELIHOOD = likelihood
    imm.POSITIVE_DEFINITE = True
    try:
        return imm.IrrepsMapFourierBLact(new_layer_id(), G, L=L, L_out=L_out)
    finally:
        imm.POSITIVE_DEFINITE = False
        imm.LIKELIHOOD = "grid"


@pytest.fixture(scope="module", params=[(g, lik) for g in GROUPS for lik in ("grid", "square")],
                ids=lambda p: f"{p[0]}-{p[1]}")
def setup(request):
    """The group, likelihood, band limits, 4000 elements and the sampling matrices at L and L_out."""
    name, likelihood = request.param
    make, L, L_out = GROUPS[name]
    G = make()
    m = new_map(G, likelihood, L, L_out)
    els, raw = elements(G, 4000, 1)
    return dict(G=G, likelihood=likelihood, L=L, L_out=L_out, els=els,
                A_in=sampling(G, m.in_irreps, els, raw), A_out=sampling(G, m.out_irreps, els, raw))


H = list(range(1, 40))   # the translated elements


def random_projected(s):
    m = new_map(s["G"], s["likelihood"], s["L"], s["L_out"])
    with torch.no_grad():
        leaf = m._leaf()
        leaf.copy_(0.4 * torch.randn_like(leaf))
        leaf[0] = 1.0     # for square, f = 0 (all blocks projected away) is degenerate
    refresh(m)
    return m


def test_uniform_at_construction(setup):
    s = setup
    m = new_map(s["G"], s["likelihood"], s["L"], s["L_out"])
    refresh(m)
    with torch.no_grad():
        lam = (s["A_out"] @ m.fts_out.double()).numpy()
        S = imm.translation_matrices(s["G"], m.out_irreps, [s["els"][i] for i in H])
        lam_h = (s["A_out"] @ torch.from_numpy(S @ m.fts_out.double().numpy()).T).numpy()
    eq = 1 - 0.5 * np.abs(lam[:, None] - lam_h).mean(0) / lam.mean()
    assert eq.min() >= 1 - 1e-6


def test_blocks_psd_and_projection_idempotent(setup):
    s = setup
    m = random_projected(s)
    c = m.fts_in.detach().double().numpy()
    worst = 0.0
    for psi, M in blocks(s["G"], m.in_irreps, c):
        if psi.is_trivial() and s["likelihood"] != "square":
            continue
        asym = np.abs(M - M.T).max()
        neg = max(0.0, -np.linalg.eigvalsh((M + M.T) / 2).min())
        worst = max(worst, (asym + neg) / max(np.abs(M).max(), 1e-12))
    assert worst < 1e-5, f"worst relative defect {worst:.1e}"
    with torch.no_grad():
        again = m.psd.project(m.fts_in.detach())
    assert float((again - m.fts_in.detach()).abs().max() / m.fts_in.detach().abs().max()) < 1e-5


def test_mode_at_identity_and_krein(setup):
    s = setup
    square = s["likelihood"] == "square"
    m = random_projected(s)
    cf = m.fts_in.detach().double().numpy().copy()
    if not square:
        cf[0] = 0.0          # the trivial coefficient (first) is not constrained
    f = (s["A_in"] @ torch.from_numpy(cf)).numpy()
    assert f.max() <= f[0] + 1e-6 * abs(f).max(), "maximum of f at the identity"
    Sin = imm.translation_matrices(s["G"], m.in_irreps, [s["els"][i] for i in H])
    f_h = (s["A_in"] @ torch.from_numpy(Sin @ cf).T).numpy()
    lhs = (np.abs(f_h - f[:, None]).max(0)) ** 2
    rhs = 2 * f[0] * (f[0] - f[H])
    assert float((lhs - rhs).max() / max(f[0] ** 2, 1e-12)) <= 1e-6, "Krein's inequality"
    with torch.no_grad():
        lam = (s["A_out"] @ m.fts_out.double()).numpy()
    rel_ = (lam.max() - lam[0]) / max(lam.max() - lam.mean(), 1e-3 * abs(lam.mean()))
    assert rel_ <= (1e-4 if square else 0.02), "the layer's λ has its maximum at the identity"


def test_gradient_marks_dirty(setup):
    s = setup
    m = random_projected(s)
    imm._RECOMPUTE_FT[m] = False
    m._leaf().grad = None
    refresh(m)
    (m.fts_out ** 2).sum().backward()
    g = m._leaf().grad
    assert g is not None and float(g.abs().max()) > 0
    assert imm._RECOMPUTE_FT[m]


@pytest.mark.slow
def test_fits_pd_target_from_uniform(setup):
    s = setup
    A_out = s["A_out"].float()
    target = new_map(s["G"], s["likelihood"], s["L"], s["L_out"])
    with torch.no_grad():
        # max / mean of the target up to ~20 (learnt likelihoods: ~1.1-3)
        target._leaf().copy_(0.15 * torch.randn_like(target._leaf()))
        target._leaf()[0] = 1.0
    refresh(target)
    with torch.no_grad():
        lam_t = A_out @ target.fts_out.float()
    m = new_map(s["G"], s["likelihood"], s["L"], s["L_out"])
    opt = torch.optim.Adam([m._leaf()], lr=0.02)
    first = None
    for _ in range(600):
        refresh(m)
        loss = ((A_out @ m.fts_out.float() - lam_t) ** 2).mean() / (lam_t ** 2).mean()
        first = float(loss) if first is None else first
        opt.zero_grad()
        loss.backward()
        opt.step()
    refresh(m)
    with torch.no_grad():
        final = float(((A_out @ m.fts_out.float() - lam_t) ** 2).mean() / (lam_t ** 2).mean())
    assert final < 0.1 * first, f"relative loss {first:.3f} -> {final:.4f}"


def test_point_conv_trains_and_keeps_mode():
    imm.POSITIVE_DEFINITE = True
    gs = g2.flipRot3dOnR3()
    G = gs.fibergroup
    in_t = FieldType(gs, [gs.irrep(0, 0), gs.irrep(1, 1)])
    out_t = FieldType(gs, [gs.irrep(0, 0), gs.irrep(1, 1), gs.irrep(1, 0)])
    conv = R3PointConv(in_t, out_t, learnable_eq=True, layer_id=new_layer_id(), L=2, L_out=4, width=1.0,
                       n_rings=2, frequencies_cutoff=2.0)
    imm.POSITIVE_DEFINITE = False
    maps = maps_of(conv)
    assert maps and all(mm.positive_definite for mm in maps)
    pos = torch.randn(64, 3) * 0.5
    x = torch.randn(64, in_t.size)
    ei = torch.combinations(torch.arange(64), 2).T
    ei = torch.cat([ei, ei.flip(0)], 1)
    opt = torch.optim.Adam(conv.parameters(), lr=0.05)
    target = torch.randn(64, out_t.size)
    for _ in range(30):
        loss = (conv(GeometricTensor(x, in_t, pos), ei).tensor - target).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    els, raw = elements(G, 4000, 2)
    worst, moved = 0.0, 0.0
    for mm in maps:
        refresh(mm)
        with torch.no_grad():
            lam = (sampling(G, mm.out_irreps, els, raw) @ mm.fts_out.double()).numpy()
        worst = max(worst, (lam.max() - lam[0]) / max(lam.max() - lam.mean(), 1e-12))
        moved = max(moved, float(lam.std() / lam.mean()))
    assert moved > 0.01, "training moved the likelihoods"
    assert worst < 0.02, "every mode is still at the identity"
