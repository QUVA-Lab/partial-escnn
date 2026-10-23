"""The layers use the likelihood that is normalised and analysed (2026-10-21 fix).

    cd benchmarks
    python test_fourier_convention.py

For lambda = A_out @ fts_out (the sampling matrix of escnn's Fourier convention), the irrep
mapping the Wigner-Eckart solver gets must be the lambda-weighted group average

    c^{jJ} = CB_{j x J} @ blockdiag(int lambda(g) psi(g) dg)  =  E_g[lambda(g) (j (x) J)(g)] @ CB,

with a non-uniform lambda. Finite groups: exact sums over all elements; SO(2), O(2): a
regular angle grid (exact for the band); SO(3), O(3): Monte Carlo (tolerance set by its
error). Before the fix the mapping matched lambda(g^-1) with every component scaled by
sqrt(d) instead (relative error 0.3-1.4 against lambda itself).
"""

import sys

import numpy as np
import torch

import common  # noqa: F401  (sets up sys.path)
from escnn import gspaces
from escnn.group import cyclic_group, dihedral_group, o2_group, o3_group, so2_group, so3_group
from escnn2.kernels.fouriernonliniearity import InvFourier, sampling_matrix_so3
import escnn2.kernels.irreps_mapping as imm

torch.set_grad_enabled(False)


def elements(G):
    if G.order() > 0:
        return list(G.elements), 1e-5
    if isinstance(G, (imm.SO2, imm.O2)):
        a = np.linspace(0, 2 * np.pi, 64, endpoint=False)
        if isinstance(G, imm.SO2):
            return [G.element(x) for x in a], 1e-5
        return [G.element((f, x)) for f in (0, 1) for x in a], 1e-5
    from scipy.spatial.transform import Rotation
    rv = Rotation.random(100_000, random_state=0).as_rotvec()
    fl = np.random.default_rng(0).integers(0, 2, len(rv))
    return (rv, fl), 0.05


def check(G, pairs, layer_id):
    m = imm.IrrepsMapFourierBLact(layer_id, G, L=2, L_out=2)
    rng = np.random.default_rng(1)
    f = np.zeros(m.out_size)
    f[0] = 1
    f[1:] = 0.3 * rng.normal(size=m.out_size - 1)
    m.register_buffer("fts_out", torch.tensor(f, dtype=torch.float32))
    imm._RECOMPUTE_FT[m] = False
    m.c, m.psi_fts, m._dev = {}, {}, m.fts_in.device
    els, tol = elements(G)
    if isinstance(els, tuple):          # SO(3) / O(3)
        rv, fl = els
        fl = fl if isinstance(G, imm.O3) else None
        A = sampling_matrix_so3(G, m.out_irreps, rv, fl)
        els = [G.element((int(x), v), param="EV") if fl is not None else G.element(v, param="EV")
               for x, v in zip(fl if fl is not None else [0] * len(rv), rv)]
    else:
        A = InvFourier(gspaces.no_base_space(G), channels=1, irreps=m.out_irreps, grid=els).A.double().numpy()
    lam = A @ f
    worst = 0.0
    for j_id, J_id in pairs:
        j, J = G.irrep(*j_id), G.irrep(*J_id)
        psis, CB = m.get_vars(j, J)
        if psis is None:
            continue
        X = CB.double().numpy() @ torch.block_diag(*[t.double() for t in m.get_fourier_transforms(psis)]).numpy()
        T = np.stack([np.kron(j(g), J(g)) for g in els])
        ref = (lam[:, None, None] * T).mean(0) @ CB.double().numpy()
        worst = max(worst, float(np.abs(ref - X).max() / np.abs(X).max()))
    return worst, tol


if __name__ == "__main__":
    ok = True
    cases = [
        ("C8", cyclic_group(8), [((1,), (1,)), ((2,), (1,)), ((1,), (3,))]),
        ("D4", dihedral_group(4), [((1, 1), (1, 1)), ((1, 1), (1, 2)), ((1, 0), (1, 1))]),
        ("SO(2)", so2_group(), [((1,), (1,)), ((2,), (1,))]),
        ("O(2)", o2_group(), [((1, 1), (1, 2)), ((1, 1), (1, 1)), ((1, 0), (1, 1))]),
        ("SO(3)", so3_group(), [((1,), (1,)), ((1,), (2,))]),
        ("O(3)", o3_group(), [((1, 1), (0, 1)), ((0, 2), (1, 1))]),
    ]
    for i, (name, G, pairs) in enumerate(cases):
        err, tol = check(G, pairs, 880000 + i)
        good = err < tol
        ok &= good
        print(f"  [{'PASS' if good else 'FAIL'}] {name:6s} mapping = E[lambda (j x J)] CB: rel err {err:.1e} (tol {tol:.0e})")
    print("ALL PASS" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)
