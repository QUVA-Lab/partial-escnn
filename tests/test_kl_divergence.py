"""IrrepsMapFourierBLact.kl_divergence: estimator choice and correctness. Port of benchmarks/test_kl_divergence.py.

1. "auto" uses the fine-grid quadrature on SO(3)/O(3) and the legacy estimator elsewhere;
   KL_ESTIMATOR = "legacy" restores the original values exactly
2. on 2D / finite groups "auto" is bit-identical to the legacy estimator
3. the quadrature estimator is non-negative and matches the continuous KL (Monte Carlo over 200k
   Haar samples) from nearly uniform to strongly peaked likelihoods, against uniform and between layers
4. it is invariant to the constant logit offset fts_in[0] (value, and zero gradient)
"""

import numpy as np
import pytest
import torch
from escnn.group import cyclic_group, dihedral_group, o2_group, o3_group, so2_group, so3_group
from scipy.spatial.transform import Rotation

import escnn2.kernels.irreps_mapping as imap
from escnn2.kernels.fouriernonliniearity import sampling_matrix_so3
from escnn2.kernels.irreps_mapping import IrrepsMapFourierBLact, _RECOMPUTE_FT


@pytest.fixture(autouse=True)
def float64():
    torch.set_default_dtype(torch.float64)


def make(G, lid):
    return IrrepsMapFourierBLact(lid(), G, L=2, L_out=2).double()


def set_fts(im, f):
    with torch.no_grad():
        im.fts_in.copy_(f)
    _RECOMPUTE_FT[im] = True
    im.get_fourier_transforms([])


def kl(im, other=None, estimator=None):
    old = imap.KL_ESTIMATOR
    if estimator is not None:
        imap.KL_ESTIMATOR = estimator
    try:
        return im.kl_divergence(other)
    finally:
        imap.KL_ESTIMATOR = old


def kl_true(A, fp, fq=None):
    logp = torch.log_softmax(A @ fp, 0)
    logq = torch.log_softmax(A @ fq, 0) if fq is not None else torch.full_like(logp, -np.log(len(logp)))
    return float((logp.exp() * (logp - logq)).sum())


ESTIMATOR_CASES = [("SO2", so2_group, (10,), "legacy"), ("O2", o2_group, (10,), "legacy"),
                   ("C8", cyclic_group, (8,), "legacy"), ("D8", dihedral_group, (8,), "legacy"),
                   ("SO3", so3_group, (), "quadrature"), ("O3", o3_group, (), "quadrature")]


@pytest.mark.parametrize("name,make_group,args,expect", ESTIMATOR_CASES, ids=[c[0] for c in ESTIMATOR_CASES])
def test_estimator_choice(name, make_group, args, expect, lid):
    im = make(make_group(*args), lid)
    f = im.fts_in.detach().clone()
    f[1:] += 0.5 * torch.randn_like(f[1:])
    set_fts(im, f)
    assert im.kl_estimator() == expect
    legacy = float(kl(im, estimator="legacy"))
    assert legacy == float(im._kl_divergence_legacy(None)), "KL_ESTIMATOR='legacy' must be the original code"
    if expect == "legacy":
        assert float(kl(im)) == legacy, "auto must be bit-identical to legacy on 2D / finite groups"


@pytest.fixture(scope="module", params=["SO3", "O3"])
def group_and_mc(request):
    G = so3_group() if request.param == "SO3" else o3_group()
    irreps = G.bl_irreps(2)
    n, seed = 200_000, 123
    rv = Rotation.random(n, random_state=seed).as_rotvec()
    flips = np.random.default_rng(seed).integers(0, 2, n) if request.param == "O3" else None
    return G, torch.from_numpy(sampling_matrix_so3(G, irreps, rv, flips))


@pytest.mark.parametrize("scale", [0.05, 0.3, 1.0, 3.0, 6.0])
def test_quadrature_matches_continuous_kl(group_and_mc, scale, lid):
    G, A_mc = group_and_mc
    im, im2 = make(G, lid), make(G, lid)
    assert A_mc.shape[1] == im.fts_in.numel()
    base, base2 = torch.randn(im.fts_in.numel()), torch.randn(im.fts_in.numel())
    f, g = base * scale, base2 * scale
    f[0] = g[0] = 1.0
    set_fts(im, f)
    set_fts(im2, g)
    est, truth = float(kl(im)), kl_true(A_mc, f)
    assert est >= 0 and abs(est - truth) <= max(0.1 * truth, 0.01), f"KL(p||U) {est:.4f}, true {truth:.4f}"
    est2, truth2 = float(kl(im, im2)), kl_true(A_mc, f, g)
    assert est2 >= 0 and abs(est2 - truth2) <= max(0.1 * truth2, 0.01), f"KL(p||q) {est2:.4f}, true {truth2:.4f}"


@pytest.mark.parametrize("make_group", [so3_group, o3_group], ids=["SO3", "O3"])
def test_quadrature_invariant_to_offset(make_group, lid):
    im = make(make_group(), lid)
    f = torch.randn(im.fts_in.numel()) * 3.0
    f[0] = 1.0
    set_fts(im, f)
    k1 = float(kl(im))
    f2 = f.clone()
    f2[0] = 8.0
    set_fts(im, f2)
    k2 = float(kl(im))
    # a dependence on the offset would be O(1); allow the float32 roundoff of the sum (one ulp on the GPU)
    assert abs(k1 - k2) <= 1e-6 * max(1.0, abs(k1))
    im.fts_in.grad = None
    _RECOMPUTE_FT[im] = True
    im.get_fourier_transforms([])
    kl(im).backward()
    assert im.fts_in.grad is not None and abs(float(im.fts_in.grad[0])) < 1e-6
