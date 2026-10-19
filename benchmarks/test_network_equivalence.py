"""Whole-network training equivalence: fused vs reference learnable path.

    cd benchmarks
    python test_network_equivalence.py                 # cnn2d, cnn2d_c8, cnn3d
    python test_network_equivalence.py --net cnn3d

The single-layer tests cannot see interactions between layers. This one runs a
few real optimizer steps of a full SteerableCNN with the loss the experiment
scripts use -- task loss + KL (layer-to-layer and vs uniform) + alignment -- so
the gradients through ``fts_out``, ``z`` and ``identity_val`` of *every* layer's
likelihood are all exercised, as is the irrepmap refresh protocol across steps
(including the cross-layer batched normalisation).

Mode A: everything fused (default). Mode B: every fusion switched off, i.e. the
original per-irrep-pair reconstruction with plain-autograd normalisation. Same
initial state (restored with load_state_dict), same data. At every step both
modes start from the same parameters; compares the losses and all parameter
gradients, then steps with the fused gradients.
"""

import argparse
import sys

import torch

import common  # noqa: F401  (sets up sys.path)
import escnn2.basissampler_singleblock as sbs
import escnn2.kernels.fouriernonliniearity as fnl
import escnn2.kernels.wignereckart_solver as wes
from bench_network import NETS
from escnn2.kernels.irreps_mapping import IrrepsMapFourierBLact, _RECOMPUTE_FT

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
# cuDNN's 3D conv backward uses atomics; without this the 3D net is not even
# reproducible against itself (see --noise-floor).
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


def set_mode(fused: bool, only=None):
    """`only` restricts the switch to one fusion level; the others stay fused."""
    sbs.FUSE_LEARNABLE_BASIS = fused if only in (None, "basis") else True
    wes.FUSE_COEFF = fused if only in (None, "coeff") else True
    fnl.FUSE_NORMALISATION = fused if only in (None, "norm") else True
    sbs.OUT_OF_PLACE_ASSEMBLY = fused if only in (None, "assembly") else True
    sbs.FUSE_DIRECT_SUM = fused if only in (None, "directsum") else True


def aux_losses(irrepmaps):
    """Same as experiments/util.py get_kl_loss + get_shift_loss (copied to avoid
    pulling in that module's wandb/plotting imports)."""
    by_id = {im.layer_id: im for im in irrepmaps}
    # 0-dim tensors rather than ints, so the result is always a tensor (a 0-dim CPU
    # tensor combines with CUDA tensors).
    kl, kl_u, shift = torch.zeros(()), torch.zeros(()), torch.zeros(())
    for lid, im in by_id.items():
        if lid == 0 or (lid - 1) not in by_id:
            kl_u = kl_u + im.kl_divergence(None).squeeze() / len(by_id)
        else:
            kl = kl + im.kl_divergence(by_id[lid - 1]).squeeze() / len(by_id)
    for im in irrepmaps:
        if hasattr(im, "shift_loss"):
            shift = shift + im.shift_loss.flatten()[0]
    return kl, kl_u, shift


def fwd_bwd(model, irrepmaps, x, labels, named):
    out = model(x)
    out = out[0] if isinstance(out, tuple) else out
    out = out.tensor if hasattr(out, "tensor") else out
    task = torch.nn.functional.cross_entropy(out, labels)
    kl, kl_u, shift = aux_losses(irrepmaps)
    loss = task + 0.3 * kl + 0.2 * kl_u + 0.5 * shift
    loss.backward()
    losses = torch.stack([task.detach(), torch.as_tensor(kl).detach(),
                          torch.as_tensor(kl_u).detach(), torch.as_tensor(shift).detach()])
    grads = {n: (p.grad.detach().clone() if p.grad is not None else None) for n, p in named}
    return losses, grads


def rel(a, b, floor=1e-6):
    # The floor keeps analytically-zero gradients (a conv bias feeding a batchnorm
    # gets ~1e-8 of roundoff) from being compared noise against noise.
    scale = max(a.abs().max().item(), b.abs().max().item(), floor)
    return (a - b).abs().max().item() / scale


def check(net, steps, batch, tol, modes=(False, True), only=None, warmup=0):
    builder, shape = NETS[net]
    if batch:
        shape = (batch, *shape[1:])
    torch.manual_seed(0)
    model = builder(True, 50 + list(NETS).index(net)).cuda().train()
    irrepmaps = list({id(m): m for m in model.modules() if isinstance(m, IrrepsMapFourierBLact)}.values())
    # A non-uniform starting likelihood, so ties are not the only case covered.
    with torch.no_grad():
        for im in irrepmaps:
            im.fts_in.add_(0.3 * torch.randn_like(im.fts_in))
    x = torch.randn(*shape, device="cuda")
    labels = torch.randint(0, 10, (shape[0],), device="cuda")
    named = list(model.named_parameters())
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    for im in irrepmaps:
        _RECOMPUTE_FT[im] = True

    # Lock-step: at every step both modes compute gradients from the *same*
    # parameters, then we step with the second mode's. Comparing free-running
    # trajectories instead is useless for the 3D net, which amplifies float
    # nondeterminism chaotically (see --noise-floor). Nothing is force-refreshed
    # between modes: the dirty flags left by the previous backward must do it.
    # Conditioning control: how much does the *reference* move its own gradients
    # when its likelihoods are nudged by one part in 1e7 (i.e. float32 roundoff)?
    # These nets amplify roundoff ~1000x in backward, so that, not 1e-7, is the
    # scale a correct reimplementation can be expected to agree to. Measured at
    # every step from that step's parameters: the amplification grows once the
    # optimizer has moved away from the initialisation (a step-0-only control made
    # the cnn3d comparison flaky at step 1).
    def sensitivity(state):
        model.load_state_dict(state)
        set_mode(modes[0], only)
        opt.zero_grad(set_to_none=True)
        g_a = fwd_bwd(model, irrepmaps, x, labels, named)[1]
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            for im in irrepmaps:
                im.fts_in.mul_(1 + 1e-7)
        g_b = fwd_bwd(model, irrepmaps, x, labels, named)[1]
        opt.zero_grad(set_to_none=True)
        model.load_state_dict(state)
        floor0 = 1e-3 * max(g.abs().max().item() for g in g_a.values() if g is not None)
        return max(rel(g_a[n], g_b[n], floor0) for n in g_a if g_a[n] is not None)

    sens = []  # per step
    ref, new = ([], []), ([], [])
    for _ in range(warmup):
        set_mode(True, only)
        opt.zero_grad(set_to_none=True)
        fwd_bwd(model, irrepmaps, x, labels, named)
    for _ in range(steps):
        state = {k: v.clone() for k, v in model.state_dict().items()}
        sens.append(sensitivity(state))
        for mode, res in zip(modes, (ref, new)):
            model.load_state_dict(state)
            set_mode(mode, only)
            opt.zero_grad(set_to_none=True)
            torch.manual_seed(1)
            l, g = fwd_bwd(model, irrepmaps, x, labels, named)
            res[0].append(l)
            res[1].append(g)
        opt.step()

    worst, where, ok = 0.0, "", True
    fails = []

    tols = [max(tol, 5 * sv) for sv in sens]

    def upd(e, label, step_tol):
        nonlocal worst, where, ok
        if e > worst:
            worst, where = e, label
        if e > step_tol:
            ok = False
            print(f"    [FAIL] {label}: rel err {e:.2e}")
            fails.append(label)

    for s in range(steps):
        upd(rel(ref[0][s], new[0][s]), f"step {s} losses (task, kl, kl_u, shift)", tols[s])
        # Floor for analytically-zero gradients (e.g. a conv bias feeding a batch
        # norm gets ~1e-8 of roundoff): judge them against the step's overall scale.
        floor = 1e-3 * max(g.abs().max().item() for g in ref[1][s].values() if g is not None)
        for n in ref[1][s]:
            a, b = ref[1][s][n], new[1][s][n]
            if (a is None) != (b is None):
                ok = False
                print(f"    [FAIL] step {s} grad {n}: None in one mode only")
            elif a is not None:
                upd(rel(a, b, floor), f"step {s} grad {n} (|g|max {a.abs().max().item():.1e})", tols[s])
    print(f"  [{'PASS' if ok else 'FAIL'}] {net}: {len(irrepmaps)} likelihoods, {steps} steps,"
          f" worst rel err {worst:.2e}   (reference's own sensitivity to 1e-7 per step: "
          + ", ".join(f"{sv:.1e}" for sv in sens) + "; tol 5x that)"
          f"\n      worst at: {where}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", nargs="*", default=["cnn2d", "cnn2d_c8", "cnn3d"])
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--noise-floor", action="store_true",
                    help="run the fused mode twice instead: shows run-to-run nondeterminism")
    ap.add_argument("--only", choices=["basis", "coeff", "norm", "assembly", "directsum"], default=None,
                    help="compare with only this fusion level switched off")
    ap.add_argument("--warmup", type=int, default=0,
                    help="untimed fused steps first, so lazy builds happen outside the comparison")
    args = ap.parse_args()
    modes = (True, True) if args.noise_floor else (False, True)
    ok = all([check(n, args.steps, args.batch, args.tol, modes, args.only, args.warmup) for n in args.net])
    set_mode(True)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
