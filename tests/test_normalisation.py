"""Fused FTSoftmaxNormalisation (`_FTSoftmaxFn`, the cross-layer batched node) vs its plain-autograd
reference. Port of benchmarks/test_normalisation.py.

Compares the normalised coefficients, `z` and `identity_val`, and the input gradient through each of
the three outputs separately and combined, including the uniform likelihood (every grid point ties
for the max, where a hand-written backward of max could drift from autograd's tie-splitting).
"""

import pytest
import torch
from escnn.group import so3_group
from escnn.gspaces import flipRot2dOnR2, rot2dOnR2, rot3dOnR3

import escnn2.kernels.fouriernonliniearity as fnl
from escnn2.kernels.fouriernonliniearity import FTSoftmaxNormalisation
from escnn2.kernels.irreps_mapping import IrrepsMapFourierBLact, _RECOMPUTE_FT
from _helpers import new_layer_id, rel

GROUPS = {
    "O2": (lambda: flipRot2dOnR2(-1), 4, dict(type="regular", N=16)),
    "SO2": (lambda: rot2dOnR2(-1), 4, dict(type="regular", N=16)),
    "SO3": (lambda: rot3dOnR3(), 2, dict(type="thomson", N=60)),
}
WEIGHTINGS = {"out": (1, 0, 0), "z": (0, 1, 0), "idv": (0, 0, 1), "all": (1, 0.7, 0.3)}
LABELS = ["out", "z", "idv", "grad"]
# CPU float32 sums in a different order than CUDA: the SO(3) input gradient lands at ~2e-5 there.
TOL = 1e-5 if torch.cuda.is_available() else 5e-5


def run(act, x, weights):
    """Outputs and input gradient for one weighting of (out, z, idv) in the loss."""
    x = x.detach().clone().requires_grad_(True)
    y = act.normalise(x)
    w_y, w_z, w_i = weights
    r = torch.randn(y.shape, generator=torch.Generator(device=x.device).manual_seed(1), device=x.device)
    loss = w_y * (y * r).sum() + w_z * act.z + w_i * (act.identity_val ** 2).sum()
    loss.backward()
    return [y.detach(), act.z.detach(), act.identity_val.detach(), x.grad]


def cases(name, device):
    make_gs, L, grid = GROUPS[name]
    gs = make_gs()
    G = gs.fibergroup
    out = []
    for idg in (False, True):
        act = FTSoftmaxNormalisation(gs, 1, G.bl_irreps(L), use_identity_grid=idg, **grid).to(device)
        F = act.rho.size
        uniform = torch.zeros(1, 1, F, device=device)
        uniform[0, 0, 0] = 1.0
        out += [(f"id_grid={idg} uniform", act, uniform),
                (f"id_grid={idg} random", act, torch.randn(1, 1, F, device=device)),
                (f"id_grid={idg} batched", act, torch.randn(3, 2, F, 2, 2, device=device))]
    act = FTSoftmaxNormalisation(gs, 1, G.bl_irreps(L), out_irreps=G.bl_irreps(L - 1), use_identity_grid=True,
                                 **grid).to(device)
    out.append(("L_out<L", act, torch.randn(1, 1, act.rho.size, device=device)))
    return out


@pytest.mark.parametrize("weighting", list(WEIGHTINGS))
@pytest.mark.parametrize("group", list(GROUPS))
def test_fused_equals_reference(group, weighting, device):
    for cname, act, x in cases(group, device):
        fnl.FUSE_NORMALISATION = False
        ref = run(act, x, WEIGHTINGS[weighting])
        fnl.FUSE_NORMALISATION = True
        new = run(act, x, WEIGHTINGS[weighting])
        errs = {label: rel(a, b) for label, a, b in zip(LABELS, ref, new)}
        assert max(errs.values()) <= TOL, f"{group} {cname}: {errs}"


@pytest.mark.parametrize("weighting", list(WEIGHTINGS))
@pytest.mark.parametrize("group", list(GROUPS))
def test_batched_equals_individual(group, weighting, device):
    """Several likelihoods normalised in one batched node vs each normalised on its own."""
    make_gs, L, grid = GROUPS[group]
    gs = make_gs()
    acts = [FTSoftmaxNormalisation(gs, 1, gs.fibergroup.bl_irreps(L), use_identity_grid=True, **grid).to(device)
            for _ in range(4)]
    assert len({a.batch_key() for a in acts}) == 1
    F = acts[0].rho.size
    xs0 = [torch.randn(F, device=device) for _ in acts]
    xs0[1] = torch.zeros(F, device=device)
    xs0[1][0] = 1.0                       # one uniform likelihood (all ties)
    used = [True, True, True, False]      # the last row does not enter the loss
    w_y, w_z, w_i = WEIGHTINGS[weighting]

    def loss_of(ys, zs, idvs):
        tot = torch.zeros((), device=device)
        for k, (y, z, idv) in enumerate(zip(ys, zs, idvs)):
            if used[k]:
                r = torch.randn(y.shape, generator=torch.Generator(device=device).manual_seed(k), device=device)
                tot = tot + w_y * (y * r).sum() + w_z * z + w_i * (idv ** 2).sum()
        return tot

    fnl.FUSE_NORMALISATION = False
    xr = [x.clone().requires_grad_(True) for x in xs0]
    ys = [a.normalise(x.view(1, 1, -1)).flatten() for a, x in zip(acts, xr)]
    zs, ids = [a.z for a in acts], [a.identity_val for a in acts]
    loss_of(ys, zs, ids).backward()
    ref = [ys, zs, ids, [x.grad for x in xr]]

    fnl.FUSE_NORMALISATION = True
    xb = [x.clone().requires_grad_(True) for x in xs0]
    ys = fnl.normalise_batched(acts, xb)
    zs, ids = [a.z for a in acts], [a.identity_val for a in acts]
    loss_of(ys, zs, ids).backward()
    new = [ys, zs, ids, [x.grad for x in xb]]

    for k in range(len(acts)):
        if not used[k]:
            assert xb[k].grad is None, f"unused row {k} got a gradient"
            continue
        for label, a, b in zip(LABELS, [r[k] for r in ref], [n[k] for n in new]):
            if a is None and b is None:
                continue
            assert a is not None and b is not None, (k, label)
            assert rel(a, b) <= TOL, f"row {k} {label}: {rel(a, b):.1e}"


def test_load_state_dict_into_batched_buffers():
    """The batched outputs become each map's fts_out buffer; load_state_dict copies into buffers in place,
    which must not hit autograd's "view of a multi-output Function modified in place" error."""
    ims = torch.nn.ModuleList([IrrepsMapFourierBLact(new_layer_id(), so3_group(), L=2, L_out=2) for _ in range(3)])
    for im in ims:
        im.get_fourier_transforms([])
    ims.load_state_dict({k: v.clone() for k, v in ims.state_dict().items()})
    for im in ims:
        _RECOMPUTE_FT[im] = False
        im.get_fourier_transforms([])
