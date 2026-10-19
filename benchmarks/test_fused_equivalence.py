"""Prove the fused constant-map path agrees with the original reconstruction.

    cd benchmarks
    python test_fused_equivalence.py

This is the decisive correctness test for the optimisation: for the *same* model and
the *same* parameters it runs the basis reconstruction both ways and compares the
sampled basis, the expanded filter, the conv output and the gradients w.r.t. both
the expansion weights and the learnable Fourier coefficients `fts_in`.

The two paths are mathematically identical -- the fused matrix is measured from the
original code -- but they sum float32 values in a different order, so agreement is
expected at roundoff level, not bitwise.

TF32 is disabled here on purpose. With TF32 convolutions (PyTorch's default for
cuDNN) the ~1e-7 difference in the filter gets quantised to TF32's ~1e-3 mantissa
granularity, and individual terms land on different sides of a rounding boundary;
summed over ~1700 taps that shows up as a ~1e-5 difference in the conv output even
though the filters agree to 1e-7. That is a property of TF32, not of the fusion, and
it would otherwise mask the quantity this test is actually about.
"""

import argparse
import sys

import torch

# common sets up sys.path for the escnn2 namespace package; import it first.
from common import CONFIGS, build_model, get_irrepmaps, make_input, set_deterministic_params

import escnn2.basissampler_singleblock as sbs
import escnn2.kernels.wignereckart_solver as wes

# See the module docstring: TF32 would mask what this test measures.
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False

TEST_CONFIGS = ["o2_small", "so2_small", "d8_small", "so3_small", "o2_profile", "so3_profile"]

# The two fusion levels are independent, so compare each against the original
# per-irrep-pair reconstruction rather than against each other.
# "assembly" is the out-of-place basis assembly (basissampler_singleblock._sample_kernel_basis);
# "original" is escnn's in-place sampling with no fusion at all.
MODES = {
    "original": dict(basis=False, coeff=False, assembly=False, ds=False),
    "out-of-place": dict(basis=False, coeff=False, assembly=True, ds=False),
    "coeff-fused": dict(basis=False, coeff=True, assembly=True, ds=False),
    "direct-sum": dict(basis=False, coeff=True, assembly=True, ds=True),
    "basis-fused": dict(basis=True, coeff=True, assembly=True, ds=True),
}


def run_once(cfg, name, mode, layer_id_offset):
    sbs.FUSE_LEARNABLE_BASIS = MODES[mode]["basis"]
    wes.FUSE_COEFF = MODES[mode]["coeff"]
    sbs.OUT_OF_PLACE_ASSEMBLY = MODES[mode]["assembly"]
    sbs.FUSE_DIRECT_SUM = MODES[mode]["ds"]
    model, in_type = build_model(cfg, learnable=True, layer_id_offset=layer_id_offset)
    set_deterministic_params(model, seed=0)
    model.train()
    x = make_input(cfg, in_type)

    _filter, _ = model.expand_parameters()
    out = model(x).tensor
    loss = out.square().mean()
    loss.backward()

    rec = {
        "filter": _filter.detach().double().cpu(),
        "out": out.detach().double().cpu(),
        "loss": loss.detach().double().cpu(),
    }
    for pname, p in sorted(model.named_parameters()):
        if p.grad is not None:
            rec[f"grad::{pname}"] = p.grad.detach().double().cpu()

    fused_info = None
    for m in model.modules():
        if isinstance(m, sbs.SingleBlockBasisSampler):
            f = getattr(m, "_fused", None)
            if f:
                fused_info = (tuple(f.T.shape), f.nbytes)
                break

    del model
    torch.cuda.empty_cache()
    return rec, fused_info


def rel_err(a, b):
    return ((a - b).abs().max() / b.abs().max().clamp_min(1e-30)).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--configs", nargs="*", default=TEST_CONFIGS)
    ap.add_argument("--tol", type=float, default=1e-5)
    args = ap.parse_args()

    failures = []
    try:
        for i, name in enumerate(args.configs):
            cfg = CONFIGS[name]
            print(f"\n--- {name} ---")
            ref, _ = run_once(cfg, name, "original", layer_id_offset=2000 + 200 * i)
            for j, mode in enumerate(["out-of-place", "coeff-fused", "direct-sum", "basis-fused"]):
                got, info = run_once(
                    cfg, name, mode, layer_id_offset=2050 + 200 * i + 50 * j
                )
                if mode == "basis-fused" and info is None:
                    print(f"  [note] {name}: basis-level map over budget,"
                          f" coeff-level fusion carries it")
                worst = max(((rel_err(got[k], ref[k]), k) for k in ref), key=lambda t: t[0])
                ok = worst[0] <= args.tol
                print(
                    f"  [{'PASS' if ok else 'FAIL'}] {mode:12s} vs original:"
                    f" worst rel err {worst[0]:.2e} ({worst[1]})"
                    + (f"   T={info[0]} {info[1]/1024**2:.1f} MiB" if info else "")
                )
                if not ok:
                    for k in sorted(ref, key=lambda k: -rel_err(got[k], ref[k]))[:3]:
                        print(f"        {rel_err(got[k], ref[k]):.2e}  {k}")
                    failures.append(f"{name}/{mode}: rel err {worst[0]:.2e} at {worst[1]}")
    finally:
        sbs.FUSE_LEARNABLE_BASIS = True
        wes.FUSE_COEFF = True
        sbs.OUT_OF_PLACE_ASSEMBLY = True
        sbs.FUSE_DIRECT_SUM = True

    if failures:
        print(f"\n{len(failures)} failure(s)")
        return 1
    print("\nfused path matches the reference reconstruction within tolerance")
    return 0


if __name__ == "__main__":
    sys.exit(main())
