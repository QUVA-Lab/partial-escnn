"""Tests of the likelihood normalisations (escnn2.kernels.irreps_mapping.LIKELIHOOD) on O(3).

    cd benchmarks && python test_likelihood.py

1. every mode is exactly uniform at initialisation;
2. the likelihood the layer uses, A_out @ fts_out, on independent Haar points, for a peaked
   likelihood: mass, minimum, distance to the exact density (printed; asserts per mode);
3. the factors "smoothed" applies equal the measured effect of convolving each Fourier
   mode with the de la Vallee Poussin kernel (Monte Carlo);
4. "square" reproduces f^2 / E[f^2] exactly for L_out >= 2 L;
5. gradients reach fts_in; KL and alignment terms are finite;
6. a learnable R3PointConv is equivariant at initialisation in every mode and trains.
"""
import sys

import numpy as np
import torch
from scipy.spatial.transform import Rotation

sys.path.append("..")
import escnn2.kernels.irreps_mapping as im_mod  # noqa: E402
from escnn.group import o3_group  # noqa: E402
from escnn2.kernels.fouriernonliniearity import sampling_matrix_so3  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
G = o3_group()
FAILS = []
_ID = [880000]


def check(name, ok, msg=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {msg}")
    if not ok:
        FAILS.append(name)


def make(mode, L=2, L_out=4):
    im_mod.LIKELIHOOD = mode
    _ID[0] += 1
    m = im_mod.IrrepsMapFourierBLact(_ID[0], G, L=L, L_out=L_out)
    im_mod.LIKELIHOOD = "grid"
    return m


def refresh(m):
    im_mod._RECOMPUTE_FT[m] = True
    m._refresh_fts()
    return m.fts_out


# independent evaluation points (not the quadrature points)
N_EV = 100_000
RV = Rotation.random(N_EV, random_state=123).as_rotvec()
FL = np.random.default_rng(123).integers(0, 2, N_EV)
TH = np.linalg.norm(RV, axis=1)
_B = {}


def basis(L):
    if L not in _B:
        _B[L] = torch.from_numpy(sampling_matrix_so3(G, G.bl_irreps(L), RV, FL))
    return _B[L]


def exact_softmax_density(fts_in, L):
    l = (basis(L) @ fts_in.double()).numpy()
    p = np.exp(l - l.max())
    return p / p.mean()


def main():
    modes = ["grid", "quadrature", "smoothed", "square"]

    # 1. uniform at initialisation
    for mode in modes:
        m = make(mode)
        out = refresh(m).detach().double()
        e0 = torch.zeros_like(out); e0[0] = 1
        check(f"1 uniform at init [{mode}]", float((out - e0).abs().max()) < 1e-5, f"max|fts_out - e0| = {float((out - e0).abs().max()):.1e}")

    # 2. a peaked likelihood (a ModelNet40 layer, L=2), in every softmax mode, L_out 2 and 4
    path = "/gpfs/work3/1/hpmlprjs/partial_escnn/runs/mn40_learnO3_s0.pt"
    try:
        lik = torch.load(path, weights_only=False)["likelihoods"]
        f_peak = lik[sorted(lik)[-1]]["fts_in"].double()
    except FileNotFoundError:
        rng = np.random.default_rng(0)
        f_peak = torch.from_numpy(rng.normal(0, 1.5, 70))
    lam = exact_softmax_density(f_peak, 2)
    print(f"   peaked test likelihood: exact density max {lam.max():.1f}")
    for L_out in (2, 4):
        for mode in ["grid", "quadrature", "smoothed"]:
            m = make(mode, 2, L_out)
            with torch.no_grad():
                m.fts_in.copy_(f_peak.float())
            fo = refresh(m).detach().double()
            eff = (basis(L_out) @ fo).numpy()
            pos = np.maximum(eff, 0)
            tv = 0.5 * np.abs(lam - pos / pos.mean()).mean()
            msg = f"L_out {L_out}: fts_out[0] {float(fo[0]):.4f}, mass {eff.mean():.4f} min {eff.min():+.3f} max {eff.max():6.2f} TV(exact) {tv:.3f}"
            if mode == "grid":
                check(f"2 used likelihood [{mode}]", True, msg + " (reference)")
            elif mode == "quadrature":
                # mass: exactly 1 by construction; the Monte Carlo evaluation has ~1% error for a peaked function
                check(f"2 used likelihood [{mode}]", abs(float(fo[0]) - 1) < 1e-5 and abs(eff.mean() - 1) < 0.015, msg)
            else:
                check(f"2 used likelihood [{mode}]", abs(float(fo[0]) - 1) < 1e-5 and abs(eff.mean() - 1) < 0.015
                      and eff.min() > -1e-3, msg)

    # 3. the smoothing factors: convolve single Fourier modes u (one matrix element of frequency l)
    #    with K numerically; (u * K)(g) = sigma_l u(g)
    L_out = 4
    m = make("smoothed", 2, L_out)
    sig = m.activation.scales.double().numpy()
    irr = G.bl_irreps(L_out)
    offs = np.cumsum([0] + [G.irrep(*i).size ** 2 for i in irr])
    rot_only = FL == 0
    rots = Rotation.from_rotvec(RV[rot_only])
    A_rot = basis(L_out).numpy()[rot_only]
    theta = np.linspace(0, np.pi, 20001); w = (1 - np.cos(theta)) / np.pi
    c = 1 / np.trapz(np.cos(theta / 2) ** (2 * L_out) * w, theta)
    Ks = [c * np.cos(np.linalg.norm((rots.inv() * rots[j]).as_rotvec(), axis=1) / 2) ** (2 * L_out) for j in range(8)]
    worst = 0.0
    for l in range(4):
        col = offs[list(irr).index((0, l))] + 1
        u = A_rot[:, col]
        est = np.median([np.mean(u * K) / u[j] for j, K in enumerate(Ks) if abs(u[j]) > 0.3])
        worst = max(worst, abs(est - sig[col]))
    check("3 smoothing factors == measured convolution", worst < 0.02, f"max |measured - applied| = {worst:.4f} (l <= 3)")

    # 4. "square" is exact for L_out >= 2 L
    for L, L_out in ((1, 2), (2, 4)):
        m = make("square", L, L_out)
        n_in = m.fts_in.numel()
        f = torch.from_numpy(np.random.default_rng(2).normal(0, 0.7, n_in)); f[0] = 1.0
        with torch.no_grad():
            m.fts_in.copy_(f.float())
        eff = (basis(L_out) @ refresh(m).detach().double()).numpy()
        fv = (basis(L) @ f).numpy()
        target = fv ** 2 / np.mean(fv ** 2)
        err = np.abs(eff - target).max() / target.max()
        check(f"4 square exact L={L} L_out={L_out}", err < 1e-2 and eff.min() > -1e-3,
              f"max rel. error {err:.1e}, min {eff.min():+.2e}")

    # 5. gradients, KL, alignment
    for mode in modes:
        m = make(mode)
        with torch.no_grad():
            m.fts_in.add_(torch.from_numpy(np.random.default_rng(3).normal(0, 0.3, m.fts_in.numel())).float())
        out = refresh(m)
        kl = m.kl_divergence(None)
        loss = (out[1:] ** 2).sum() + kl + m.shift_loss.sum()
        loss.backward()
        g = m.fts_in.grad
        check(f"5 gradients [{mode}]", g is not None and torch.isfinite(g).all() and float(g.abs().max()) > 0
              and torch.isfinite(kl) and float(kl) >= -1e-6,
              f"KL {float(kl):.4f}, shift {float(m.shift_loss.sum()):.4f}, |grad| {float(g.abs().max()):.2e}")

    # 6. a learnable point convolution in each mode
    from escnn import nn
    from escnn2 import gspaces
    from escnn2.pointconv import R3PointConv
    gs = gspaces.flipRot3dOnR3()
    t_in = nn.FieldType(gs, [gs.trivial_repr, G.standard_representation()])
    t_out = nn.FieldType(gs, [G.standard_representation()] * 2)
    for i, mode in enumerate(modes):
        im_mod.LIKELIHOOD = mode
        conv = R3PointConv(t_in, t_out, learnable_eq=True, layer_id=870000 + 10 * i, L=2, L_out=4,
                           rings=[0.0, 0.5, 1.0], sigma=0.3, frequencies_cutoff=lambda r: 2 * r)
        im_mod.LIKELIHOOD = "grid"
        conv.eval()
        errs = conv.check_equivariance(atol=1e-4, rtol=1e-4)
        e = max(float(np.max(x[1])) for x in errs) if errs else 0.0
        conv.train()
        x = torch.randn(64, t_in.size)
        pos = torch.randn(64, 3)
        ei = torch.stack([torch.randint(64, (400,)), torch.randint(64, (400,))])
        y = conv(nn.GeometricTensor(x, t_in, pos), ei, edge_delta=(pos[ei[0]] - pos[ei[1]]) / 3)
        y.tensor.square().mean().backward()
        ims = [mm for mm in conv.modules() if isinstance(mm, im_mod.IrrepsMapFourierBLact)]
        got = all(mm.fts_in.grad is not None for mm in ims)
        check(f"6 point conv [{mode}]", e < 1e-3 and got, f"equivariance error at init {e:.1e}, fts_in grads {got}")

    print("\nALL PASSED" if not FAILS else f"\nFAILED: {FAILS}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
