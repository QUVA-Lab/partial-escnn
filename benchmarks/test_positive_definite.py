"""Positive-definite likelihoods (escnn2.kernels.irreps_mapping.POSITIVE_DEFINITE, CLI --pd).

    cd benchmarks
    python test_positive_definite.py

For O(3), SO(3), O(2) and SO(2) (irreps of complex type), "grid" and "square":
1. random coefficients, after a refresh (which projects): every Fourier block of the function
   (the logits for grid, nontrivial irreps; f for square, all irreps) is symmetric positive
   semidefinite; the projection is idempotent
2. the function's maximum is at the identity, and Krein's inequality holds:
   sup_g |f(h^-1 g) - f(g)|^2 <= 2 f(e) (f(e) - f(h)); the likelihood the layer uses
   (A_out @ fts_out) has its maximum at the identity too
3. at construction lambda is exactly uniform (eq(h) = 1)
4. gradients reach fts_in and mark the map dirty
5. from the uniform start, Adam on the projected coefficients fits a non-uniform
   positive-definite target likelihood, more peaked than any learnt one (the regression test
   for the B B^T factorisation, whose blocks collapsed to zero and stayed there)
6. a learnable R3PointConv with positive-definite likelihoods trains (forward / backward) and
   keeps the mode of every likelihood at the identity after steps on a random objective
"""

import sys

import numpy as np
import torch
from scipy.spatial.transform import Rotation

import common  # noqa: F401  (sets up sys.path)
from escnn import gspaces
from escnn.group import o2_group, o3_group, so2_group, so3_group
from escnn.nn import FieldType, GeometricTensor
import escnn2.kernels.irreps_mapping as imm
from escnn2.kernels.fouriernonliniearity import InvFourier, sampling_matrix_so3
from escnn2 import gspaces as g2
from escnn2.pointconv import R3PointConv

torch.manual_seed(0)
_LID = [62000]


class Checker:
    def __init__(self):
        self.ok = True

    def __call__(self, cond, label, detail=""):
        print(f"  [{'PASS' if cond else 'FAIL'}] {label}{': ' + detail if detail else ''}")
        self.ok &= bool(cond)


def lid():
    _LID[0] += 10
    return _LID[0]


def elements(G, n, seed):
    """n random elements, the identity first."""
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
        return imm.IrrepsMapFourierBLact(lid(), G, L=L, L_out=L_out)
    finally:
        imm.POSITIVE_DEFINITE = False
        imm.LIKELIHOOD = "grid"


def refresh(m):
    imm._RECOMPUTE_FT[m] = True
    m._refresh_fts()


def run(chk, name, G, likelihood, L, L_out):
    print(f"--- {name}, {likelihood}")
    m = new_map(G, likelihood, L, L_out)
    pd = m.psd
    square = likelihood == "square"
    els, raw = elements(G, 4000, 1)
    A_in, A_out = sampling(G, m.in_irreps, els, raw), sampling(G, m.out_irreps, els, raw)

    # 3. near uniform at construction
    refresh(m)
    with torch.no_grad():
        lam = (A_out @ m.fts_out.double()).numpy()
    H = list(range(1, 40))
    S = imm.translation_matrices(G, m.out_irreps, [els[i] for i in H])
    with torch.no_grad():
        lam_h = (A_out @ torch.from_numpy(S @ m.fts_out.double().numpy()).T).numpy()
    eq = 1 - 0.5 * np.abs(lam[:, None] - lam_h).mean(0) / lam.mean()
    chk(eq.min() >= 1 - 1e-6, "3. exactly uniform at construction", f"min eq {eq.min():.7f}")

    # 1. random coefficients -> projected PSD blocks
    with torch.no_grad():
        leaf = m._leaf()
        leaf.copy_(0.4 * torch.randn_like(leaf))
        leaf[0] = 1.0     # trivial coefficient first; for square, f = 0 (all blocks projected away) is degenerate
    refresh(m)
    c = m.fts_in.detach().double().numpy()
    worst = 0.0
    for psi, M in blocks(G, m.in_irreps, c):
        if psi.is_trivial() and not square:
            continue
        asym = np.abs(M - M.T).max()
        neg = max(0.0, -np.linalg.eigvalsh((M + M.T) / 2).min())
        worst = max(worst, (asym + neg) / max(np.abs(M).max(), 1e-12))
    chk(worst < 1e-5, "1. every block symmetric PSD", f"worst relative defect {worst:.1e}")
    with torch.no_grad():
        again = pd.project(m.fts_in.detach())
    err = float((again - m.fts_in.detach()).abs().max() / m.fts_in.detach().abs().max())
    chk(err < 1e-5, "1. the projection is idempotent", f"{err:.1e}")

    # 2. mode at e and Krein's inequality for the parametrised function (nontrivial part for grid)
    cf = c.copy()
    if not square:
        cf[0] = 0.0          # the trivial coefficient comes first: the constant is not constrained
    f = (A_in @ torch.from_numpy(cf)).numpy()
    chk(f.max() <= f[0] + 1e-6 * abs(f).max(), "2. maximum of f at the identity", f"max - f(e) {f.max() - f[0]:+.1e}")
    Sin = imm.translation_matrices(G, m.in_irreps, [els[i] for i in H])
    f_h = (A_in @ torch.from_numpy(Sin @ cf).T).numpy()
    lhs = (np.abs(f_h - f[:, None]).max(0)) ** 2
    rhs = 2 * f[0] * (f[0] - f[H])
    slack = float((lhs - rhs).max() / max(f[0] ** 2, 1e-12))
    chk(slack <= 1e-6, "2. Krein: sup|f(h^-1 g) - f(g)|^2 <= 2 f(e)(f(e) - f(h))", f"max excess {slack:+.1e}")
    with torch.no_grad():
        lam = (A_out @ m.fts_out.double()).numpy()
    tol = 1e-4 if square else 0.02
    rel = (lam.max() - lam[0]) / max(lam.max() - lam.mean(), 1e-3 * abs(lam.mean()))   # uniform: 0
    chk(rel <= tol, "2. the layer's lambda has its maximum at the identity", f"(max - lambda(e)) / (max - mean) {rel:+.1e}"
        + (f" [f(e) {f[0]:.3f}, max|f| {np.abs(f).max():.3f}, lambda(e) {lam[0]:.3f}, max {lam.max():.3f} at {int(lam.argmax())},"
           f" fts_in {np.round(c, 3).tolist()}]" if rel > tol else ""))

    # 4. gradients
    imm._RECOMPUTE_FT[m] = False
    m._leaf().grad = None
    refresh(m)
    (m.fts_out ** 2).sum().backward()
    g = m._leaf().grad
    chk(g is not None and float(g.abs().max()) > 0 and imm._RECOMPUTE_FT[m], "4. gradient reaches fts_in, map dirty")

    # 5. fit a non-uniform positive-definite target from the uniform start
    target_map = new_map(G, likelihood, L, L_out)
    with torch.no_grad():
        # max / mean of the target up to ~20 (learnt likelihoods: ~1.1-3); far more peaked targets
        # (max / mean ~250) are not reached from uniform, constrained or not by this test's budget
        target_map._leaf().copy_(0.15 * torch.randn_like(target_map._leaf()))
        target_map._leaf()[0] = 1.0
    refresh(target_map)
    with torch.no_grad():
        lam_t = A_out.float() @ target_map.fts_out.float()
    m = new_map(G, likelihood, L, L_out)
    opt = torch.optim.Adam([m._leaf()], lr=0.02)
    first = None
    for _ in range(600):
        refresh(m)
        loss = ((A_out.float() @ m.fts_out.float() - lam_t) ** 2).mean() / (lam_t ** 2).mean()
        first = float(loss) if first is None else first
        opt.zero_grad()
        loss.backward()
        opt.step()
    refresh(m)
    with torch.no_grad():
        final = float(((A_out.float() @ m.fts_out.float() - lam_t) ** 2).mean() / (lam_t ** 2).mean())
    chk(final < 0.1 * first, "5. from uniform, Adam fits a non-uniform PD target", f"relative loss {first:.3f} -> {final:.4f}")


def run_conv(chk):
    print("--- R3PointConv O(3), grid")
    imm.POSITIVE_DEFINITE = True
    try:
        gs = g2.flipRot3dOnR3()
        G = gs.fibergroup
        in_t = FieldType(gs, [gs.irrep(0, 0), gs.irrep(1, 1)])
        out_t = FieldType(gs, [gs.irrep(0, 0), gs.irrep(1, 1), gs.irrep(1, 0)])
        conv = R3PointConv(in_t, out_t, learnable_eq=True, layer_id=lid(), L=2, L_out=4, width=1.0, n_rings=2,
                           frequencies_cutoff=2.0)
    finally:
        imm.POSITIVE_DEFINITE = False
    maps = [mm for mm in conv.modules() if isinstance(mm, imm.IrrepsMapFourierBLact)]
    chk(len(maps) > 0 and all(mm.positive_definite for mm in maps), "6. the conv's irrep maps are positive definite")
    pos = torch.randn(64, 3) * 0.5
    x = torch.randn(64, in_t.size)
    ei = torch.combinations(torch.arange(64), 2).T
    ei = torch.cat([ei, ei.flip(0)], 1)
    opt = torch.optim.Adam(conv.parameters(), lr=0.05)
    target = torch.randn(64, out_t.size)
    for _ in range(30):
        y = conv(GeometricTensor(x, in_t, pos), ei).tensor
        loss = (y - target).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    els, raw = elements(G, 4000, 2)
    worst = 0.0
    moved = 0.0
    for mm in maps:
        refresh(mm)
        A_out = sampling(G, mm.out_irreps, els, raw)
        with torch.no_grad():
            lam = (A_out @ mm.fts_out.double()).numpy()
        worst = max(worst, (lam.max() - lam[0]) / max(lam.max() - lam.mean(), 1e-12))
        moved = max(moved, float(lam.std() / lam.mean()))
    chk(moved > 0.01, "6. training moved the likelihoods", f"max std/mean {moved:.3f}")
    chk(worst < 0.02, "6. ... and every mode is still at the identity", f"max (max - lambda(e)) / (max - mean) {worst:.1e}")


if __name__ == "__main__":
    chk = Checker()
    for name, G, L, Lo in [("O(3)", o3_group(), 2, 4), ("SO(3)", so3_group(), 2, 4),
                           ("O(2)", o2_group(), 3, 6), ("SO(2)", so2_group(), 3, 6)]:
        for lik in ("grid", "square"):
            run(chk, name, G, lik, L, Lo)
    run_conv(chk)
    print("ALL PASS" if chk.ok else "SOME FAILED")
    sys.exit(0 if chk.ok else 1)
