"""Whole-network training equivalence: fused vs reference learnable path.
Port of benchmarks/test_network_equivalence.py, on any device.

A few optimiser steps of a full SteerableCNN with the experiment scripts' loss (task + layer-to-layer KL +
KL to uniform + alignment), so the gradients through fts_out, z and identity_val of every likelihood and the
refresh protocol across steps are all exercised. Lock-step: at every step both modes (everything fused /
every fusion off) compute gradients from the same parameters, then the optimiser steps with the fused ones.
Tolerance: max(1e-4, 5 x the reference's own gradient change when its likelihoods are scaled by 1 + 1e-7),
since these networks amplify float32 roundoff ~1000x in backward.
"""

import pytest
import torch

import escnn2.basissampler_singleblock as sbs
import escnn2.kernels.fouriernonliniearity as fnl
import escnn2.kernels.wignereckart_solver as wes
from bench_network import NETS
from escnn2.kernels.irreps_mapping import _RECOMPUTE_FT
from _helpers import aux_losses, maps_of, new_iteration

STEPS, TOL = 3, 1e-4


def set_mode(fused):
    sbs.FUSE_LEARNABLE_BASIS = wes.FUSE_COEFF = fnl.FUSE_NORMALISATION = fused
    sbs.OUT_OF_PLACE_ASSEMBLY = sbs.FUSE_DIRECT_SUM = fused


def fwd_bwd(model, irrepmaps, x, labels, named):
    out = model(x)
    out = out[0] if isinstance(out, tuple) else out
    out = out.tensor if hasattr(out, "tensor") else out
    task = torch.nn.functional.cross_entropy(out, labels)
    kl, kl_u, shift = aux_losses(irrepmaps)
    (task + 0.3 * kl + 0.2 * kl_u + 0.5 * shift).backward()
    losses = torch.stack([t.detach().cpu() for t in (task, kl, kl_u, shift)])
    return losses, {n: (p.grad.detach().clone() if p.grad is not None else None) for n, p in named}


def rel(a, b, floor=1e-6):
    # the floor keeps analytically-zero gradients (a conv bias feeding a batch norm) from comparing noise to noise
    return (a - b).abs().max().item() / max(a.abs().max().item(), b.abs().max().item(), floor)


@pytest.mark.slow
@pytest.mark.parametrize("net", list(NETS))
def test_fused_equals_reference_over_training(net, device, monkeypatch):
    if device == "cuda":   # cuDNN's 3D conv backward is not reproducible against itself otherwise
        monkeypatch.setattr(torch.backends.cudnn, "deterministic", True)
        monkeypatch.setattr(torch.backends.cudnn, "benchmark", False)
    builder, shape = NETS[net]
    torch.manual_seed(0)
    model = builder(True, new_iteration()).to(device).train()
    irrepmaps = maps_of(model)
    with torch.no_grad():       # a non-uniform start, so ties are not the only case covered
        for im in irrepmaps:
            im.fts_in.add_(0.3 * torch.randn_like(im.fts_in))
    x = torch.randn(*shape, device=device)
    labels = torch.randint(0, 10, (shape[0],), device=device)
    named = list(model.named_parameters())
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    for im in irrepmaps:
        _RECOMPUTE_FT[im] = True

    def sensitivity(state):
        """How much the reference moves its own gradients when its likelihoods change by 1e-7 (relative)."""
        model.load_state_dict(state)
        set_mode(False)
        opt.zero_grad(set_to_none=True)
        g_a = fwd_bwd(model, irrepmaps, x, labels, named)[1]
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            for im in irrepmaps:
                im.fts_in.mul_(1 + 1e-7)
        g_b = fwd_bwd(model, irrepmaps, x, labels, named)[1]
        opt.zero_grad(set_to_none=True)
        model.load_state_dict(state)
        floor = 1e-3 * max(g.abs().max().item() for g in g_a.values() if g is not None)
        return max(rel(g_a[n], g_b[n], floor) for n in g_a if g_a[n] is not None)

    failures = []
    for step in range(STEPS):
        state = {k: v.clone() for k, v in model.state_dict().items()}
        tol = max(TOL, 5 * sensitivity(state))
        res = []
        for fused in (False, True):
            model.load_state_dict(state)
            set_mode(fused)
            opt.zero_grad(set_to_none=True)
            torch.manual_seed(1)
            res.append(fwd_bwd(model, irrepmaps, x, labels, named))
        opt.step()
        (l_ref, g_ref), (l_new, g_new) = res
        if rel(l_ref, l_new) > tol:
            failures.append(f"step {step} losses: {rel(l_ref, l_new):.2e} (tol {tol:.1e})")
        floor = 1e-3 * max(g.abs().max().item() for g in g_ref.values() if g is not None)
        for n in g_ref:
            a, b = g_ref[n], g_new[n]
            if (a is None) != (b is None):
                failures.append(f"step {step} grad {n}: None in one mode only")
            elif a is not None and rel(a, b, floor) > tol:
                failures.append(f"step {step} grad {n}: {rel(a, b, floor):.2e} (tol {tol:.1e})")
    assert not failures, "\n".join(failures)
