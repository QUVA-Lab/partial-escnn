"""IrrepsMapFourierBLact.kl_divergence: estimator choice and correctness.

    cd benchmarks
    python test_kl_divergence.py

1. "auto" uses the fine-grid quadrature where the normalisation grid is not an exact
   quadrature rule (SO(3), O(3)) and the legacy estimator elsewhere (2D / finite
   groups), and KL_ESTIMATOR = "legacy" restores the original values exactly
2. on 2D / finite groups "auto" is bit-identical to the legacy estimator
3. the quadrature estimator is non-negative and matches the continuous KL (Monte Carlo
   over 200k Haar samples) from nearly uniform to strongly peaked likelihoods, both
   against the uniform prior and between two layers
4. it is invariant to the constant logit offset fts_in[0] (value, and zero gradient),
   unlike the legacy estimator on SO(3)/O(3)
"""

import sys

import numpy as np
import torch
from escnn.group import cyclic_group, dihedral_group, o2_group, o3_group, so2_group, so3_group
from scipy.spatial.transform import Rotation

import common  # noqa: F401  (sets up sys.path)
import escnn2.kernels.irreps_mapping as imap
from escnn2.kernels.fouriernonliniearity import sampling_matrix_so3
from escnn2.kernels.irreps_mapping import IrrepsMapFourierBLact, _RECOMPUTE_FT

_LID = [50000]


def make(G, L=2, L_out=2):
    _LID[0] += 1
    return IrrepsMapFourierBLact(_LID[0], G, L=L, L_out=L_out).double()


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


def mc_matrix(G, irreps, n=200_000, seed=123):
    rv = Rotation.random(n, random_state=seed).as_rotvec()
    flips = np.random.default_rng(seed).integers(0, 2, n) if isinstance(G, type(o3_group())) else None
    return torch.from_numpy(sampling_matrix_so3(G, irreps, rv, flips))


def kl_true(A, fp, fq=None):
    lp = A @ fp
    logp = torch.log_softmax(lp, 0)
    logq = torch.log_softmax(A @ fq, 0) if fq is not None else torch.full_like(logp, -np.log(len(lp)))
    return float((logp.exp() * (logp - logq)).sum())


class Checker:
    def __init__(self):
        self.ok = True

    def __call__(self, cond, label, detail=""):
        print(f"  [{'PASS' if cond else 'FAIL'}] {label}{': ' + detail if detail else ''}")
        self.ok &= bool(cond)


def main():
    torch.set_default_dtype(torch.float64)
    chk = Checker()
    torch.manual_seed(0)

    print("1./2. estimator choice; legacy flag; 2D groups unchanged")
    for name, G, expect in [("SO2", so2_group(10), "legacy"), ("O2", o2_group(10), "legacy"),
                            ("C8", cyclic_group(8), "legacy"), ("D8", dihedral_group(8), "legacy"),
                            ("SO3", so3_group(), "quadrature"), ("O3", o3_group(), "quadrature")]:
        im = make(G)
        f = im.fts_in.detach().clone()
        f[1:] += 0.5 * torch.randn_like(f[1:])
        set_fts(im, f)
        chk(im.kl_estimator() == expect, f"{name}: auto -> {im.kl_estimator()}")
        legacy = float(kl(im, estimator="legacy"))
        chk(legacy == float(im._kl_divergence_legacy(None)), f"{name}: KL_ESTIMATOR='legacy' = original code")
        if expect == "legacy":
            chk(float(kl(im)) == legacy, f"{name}: auto bit-identical to legacy", f"{legacy:.6f}")

    for name, G in [("SO3", so3_group()), ("O3", o3_group())]:
        print(f"3./4. {name}: quadrature estimator vs the continuous KL")
        im, im2 = make(G), make(G)
        A_mc = mc_matrix(G, im.in_irreps)
        base = torch.randn(im.fts_in.numel())
        base2 = torch.randn(im.fts_in.numel())
        for scale in (0.05, 0.3, 1.0, 3.0, 6.0):
            f = base * scale
            f[0] = 1.0
            g = base2 * scale
            g[0] = 1.0
            set_fts(im, f)
            set_fts(im2, g)
            est, truth = float(kl(im)), kl_true(A_mc, f)
            leg = float(kl(im, estimator="legacy"))
            tol = max(0.1 * truth, 0.01)
            chk(est >= 0 and abs(est - truth) <= tol,
                f"scale {scale:4.2f}: KL(p||U) quadrature {est:7.4f}, true {truth:7.4f} (legacy {leg:+8.4f})")
            est2, truth2 = float(kl(im, im2)), kl_true(A_mc, f, g)
            chk(est2 >= 0 and abs(est2 - truth2) <= max(0.1 * truth2, 0.01),
                f"scale {scale:4.2f}: KL(p||q)  quadrature {est2:7.4f}, true {truth2:7.4f}")
        # constant offset: value and gradient
        f = base * 3.0
        f[0] = 1.0
        set_fts(im, f)
        k1 = float(kl(im))
        f2 = f.clone()
        f2[0] = 8.0
        set_fts(im, f2)
        k2 = float(kl(im))
        im.fts_in.grad = None
        _RECOMPUTE_FT[im] = True
        im.get_fourier_transforms([])
        kl(im).backward()
        assert im.fts_in.grad is not None
        g0 = float(im.fts_in.grad[0])
        chk(abs(k1 - k2) < 1e-9 and abs(g0) < 1e-9,
            "invariant to fts_in[0]", f"KL {k1:.6f} vs {k2:.6f}, d/d fts_in[0] = {g0:.1e}")
        im.fts_in.grad = None
        _RECOMPUTE_FT[im] = True
        im.get_fourier_transforms([])
        kl(im, estimator="legacy").backward()
        assert im.fts_in.grad is not None
        print(f"  [INFO] legacy estimator: d/d fts_in[0] = {float(im.fts_in.grad[0]):+.3e} "
              f"(non-zero -> the offset drifts under Adam)")

    print("PASS" if chk.ok else "FAIL")
    return 0 if chk.ok else 1


if __name__ == "__main__":
    sys.exit(main())
