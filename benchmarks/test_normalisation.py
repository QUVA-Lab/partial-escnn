"""Fused FTSoftmaxNormalisation (`_FTSoftmaxFn`) vs its plain-autograd reference.

    cd benchmarks
    python test_normalisation.py

Compares the normalised coefficients, `z` and `identity_val`, and the gradient
w.r.t. the input through each of the three outputs separately and combined. Runs
the uniform-likelihood case explicitly: there every grid point ties for the max,
which is exactly where a hand-written backward of max/maximum could drift from
autograd's tie-splitting.
"""

import sys

import torch

import common  # noqa: F401  (sets up sys.path)
import escnn2.kernels.fouriernonliniearity as fnl
from escnn.gspaces import flipRot2dOnR2, rot2dOnR2, rot3dOnR3
from escnn2.kernels.fouriernonliniearity import FTSoftmaxNormalisation

torch.backends.cuda.matmul.allow_tf32 = False


def run(act, x, weights):
    """Outputs and input-gradient for one weighting of (out, z, idv) in the loss."""
    x = x.detach().clone().requires_grad_(True)
    y = act.normalise(x)
    w_y, w_z, w_i = weights
    gen = torch.Generator(device=x.device).manual_seed(1)
    r = torch.randn(y.shape, generator=gen, device=x.device)
    loss = w_y * (y * r).sum() + w_z * act.z + w_i * (act.identity_val ** 2).sum()
    loss.backward()
    return [y.detach(), act.z.detach(), act.identity_val.detach(), x.grad]


def rel(a, b):
    scale = max(a.abs().max().item(), b.abs().max().item(), 1e-12)
    return (a - b).abs().max().item() / scale


def main():
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cases = []
    for name, gs, L in [
        ("O2", flipRot2dOnR2(-1), 4),
        ("SO2", rot2dOnR2(-1), 4),
        ("SO3", rot3dOnR3(), 2),
    ]:
        G = gs.fibergroup
        irreps = G.bl_irreps(L)
        grid_type, grid_n = ("thomson", 60) if name == "SO3" else ("regular", 16)
        for idg in (False, True):
            act = FTSoftmaxNormalisation(gs, 1, irreps, use_identity_grid=idg, type=grid_type, N=grid_n).to(dev)
            F = act.rho.size
            uniform = torch.zeros(1, 1, F, device=dev)
            uniform[0, 0, 0] = 1.0
            cases.append((f"{name} id_grid={idg} uniform", act, uniform))
            cases.append((f"{name} id_grid={idg} random", act, torch.randn(1, 1, F, device=dev)))
            cases.append((f"{name} id_grid={idg} batched", act, torch.randn(3, 2, F, 2, 2, device=dev)))
        # different output bandlimit
        act = FTSoftmaxNormalisation(
            gs, 1, irreps, out_irreps=G.bl_irreps(L - 1), use_identity_grid=True, type=grid_type, N=grid_n
        ).to(dev)
        cases.append((f"{name} L_out<L", act, torch.randn(1, 1, act.rho.size, device=dev)))

    weightings = {"out": (1, 0, 0), "z": (0, 1, 0), "idv": (0, 0, 1), "all": (1, 0.7, 0.3)}
    labels = ["out", "z", "idv", "grad"]
    worst, ok = 0.0, True
    for cname, act, x in cases:
        for wname, w in weightings.items():
            fnl.FUSE_NORMALISATION = False
            ref = run(act, x, w)
            fnl.FUSE_NORMALISATION = True
            new = run(act, x, w)
            errs = [rel(a, b) for a, b in zip(ref, new)]
            e = max(errs)
            worst = max(worst, e)
            if e > 1e-5:
                ok = False
                print(f"[FAIL] {cname:28s} loss={wname:4s} "
                      + " ".join(f"{l}={v:.1e}" for l, v in zip(labels, errs)))
    n_cmp = len(cases) * len(weightings)

    # Several likelihoods normalised in one batched node (what IrrepsMapFourierBLact
    # does for a whole model) vs each normalised on its own by the reference.
    for name, gs, L, grid_kw in [
        ("O2", flipRot2dOnR2(-1), 4, dict(type="regular", N=16)),
        ("SO2", rot2dOnR2(-1), 4, dict(type="regular", N=16)),
        ("SO3", rot3dOnR3(), 2, dict(type="thomson", N=60)),
    ]:
        irreps = gs.fibergroup.bl_irreps(L)
        acts = [FTSoftmaxNormalisation(gs, 1, irreps, use_identity_grid=True, **grid_kw).to(dev)
                for _ in range(4)]
        assert len({a.batch_key() for a in acts}) == 1
        F = acts[0].rho.size
        xs0 = [torch.randn(F, device=dev) for _ in acts]
        xs0[1] = torch.zeros(F, device=dev); xs0[1][0] = 1.0   # one uniform (all ties)
        used = [True, True, True, False]                        # last row unused by the loss
        for wname, (w_y, w_z, w_i) in weightings.items():
            def loss_of(ys, zs, idvs):
                tot = torch.zeros((), device=dev)
                for k, (y, z, idv) in enumerate(zip(ys, zs, idvs)):
                    if used[k]:
                        r = torch.randn(y.shape, generator=torch.Generator(device=dev).manual_seed(k), device=dev)
                        tot = tot + w_y * (y * r).sum() + w_z * z + w_i * (idv ** 2).sum()
                return tot
            # reference
            fnl.FUSE_NORMALISATION = False
            xr = [x.clone().requires_grad_(True) for x in xs0]
            ys, zs, ids = [], [], []
            for a, x in zip(acts, xr):
                ys.append(a.normalise(x.view(1, 1, -1)).flatten()); zs.append(a.z); ids.append(a.identity_val)
            loss_of(ys, zs, ids).backward()
            ref = [ys, zs, ids, [x.grad for x in xr]]
            # batched
            fnl.FUSE_NORMALISATION = True
            xb = [x.clone().requires_grad_(True) for x in xs0]
            ys = fnl.normalise_batched(acts, xb)
            zs = [a.z for a in acts]; ids = [a.identity_val for a in acts]
            loss_of(ys, zs, ids).backward()
            new = [ys, zs, ids, [x.grad for x in xb]]
            for k in range(len(acts)):
                if not used[k]:
                    if xb[k].grad is not None:
                        ok = False
                        print(f"[FAIL] {name} batched: unused row {k} got a gradient")
                    continue
                for l, a, b in zip(labels, [r[k] for r in ref], [nw[k] for nw in new]):
                    if a is None and b is None:
                        continue
                    assert a is not None and b is not None, (name, k, l)
                    e = rel(a.detach(), b.detach())
                    worst = max(worst, e); n_cmp += 1
                    if e > 1e-5:
                        ok = False
                        print(f"[FAIL] {name} batched row {k} loss={wname} {l}={e:.1e}")

    # Regression: the batched outputs become each irrepmap's fts_out buffer, and
    # load_state_dict copies into buffers in place; that must not hit autograd's
    # "view of a multi-output Function modified in place" error on the next forward.
    from escnn.group import so3_group
    from escnn2.kernels.irreps_mapping import IrrepsMapFourierBLact, _RECOMPUTE_FT
    ims = torch.nn.ModuleList([IrrepsMapFourierBLact(88000 + i, so3_group(), L=2, L_out=2) for i in range(3)])
    for im in ims:
        im.get_fourier_transforms([])
    try:
        ims.load_state_dict({k: v.clone() for k, v in ims.state_dict().items()})
        for im in ims:
            _RECOMPUTE_FT[im] = False
            im.get_fourier_transforms([])
        print("load_state_dict into batched fts_out buffers: OK")
    except RuntimeError as e:
        ok = False
        print(f"[FAIL] load_state_dict into batched fts_out buffers: {str(e)[:100]}")

    print(f"{n_cmp} comparisons, worst rel err {worst:.2e}")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
