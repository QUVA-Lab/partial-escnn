"""Numerical regression tests for the learnable degree-of-equivariance path.

No pytest in the project venv, so this is a plain script with an exit code.

    cd benchmarks
    python test_numerics.py --save      # capture goldens from the current code
    python test_numerics.py             # compare current code against goldens

For every config we record, with fixed parameters and a fixed input:
  * the expanded filter (the steerable basis contracted with the weights),
  * the conv output,
  * d(loss)/d(weights) and d(loss)/d(fts_in)   <- the learnable Fourier coefficients,
  * the raw c^{jj'} irrep-mapping matrices,
  * the equivariance error of the layer.

Gradients matter as much as the forward values: several of the optimisations here
rewrite how the coefficients are contracted, and it is entirely possible to keep
the forward pass identical while breaking the backward pass.
"""

import argparse
import os
import sys

import numpy as np
import torch

from escnn.group import CyclicGroup, DihedralGroup, O2, O3

from common import (
    CONFIGS,
    build_model,
    get_irrepmaps,
    make_input,
    set_deterministic_params,
)

GOLDEN_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "goldens.pt")


def irrep_pairs(model):
    """All (j_basis, j_cg) irrep pairs the layer's mapping is queried with."""
    from escnn2.kernels.wignereckart_solver import (
        LearnableRestrictedWignerEckartBasis,
        LearnableWignerEckartBasis,
    )

    keys = set()
    for b in model.modules():
        if isinstance(b, LearnableWignerEckartBasis):
            for j in b.js:
                for j_cg, _ in b._js_cg:
                    keys.add((j, j_cg))
        elif isinstance(b, LearnableRestrictedWignerEckartBasis):
            for j_star in b.js:
                for j_cg, _ in b._js_G:
                    for j, _ in b._j_stars_restriction[j_star]:
                        keys.add((j, j_cg))
    return keys

# Configs used for numerics. The big `*_profile` ones are the same code paths as
# their `*_small` counterparts, just wider, so we test the cheap ones plus one
# wide 2D case to cover the multi-field blocking.
TEST_CONFIGS = ["o2_small", "so2_small", "d8_small", "so3_small", "o2_profile"]


# ---------------------------------------------------------------------------
# Exact steerable-kernel-constraint residual
# ---------------------------------------------------------------------------
# A steerable kernel satisfies  op_h(kappa) == psi_out(h)^T kappa psi_in(h),  where
# op_h is the action of h on the base space. For 90-degree rotations and
# reflections on a k^d grid that action is an exact permutation of grid points, so
# the residual is interpolation-free and vanishes to machine precision on an
# exactly equivariant layer. That makes it a far sharper invariant than comparing
# conv outputs of resampled inputs.
#
# Rather than deriving the mapping between group elements and torch.rot90/flip
# calls by hand (the 3D axis conventions in get_grid_coords are fiddly), we
# discover which pairs match using a vanilla non-learnable escnn conv as an
# oracle, then reuse exactly those pairs to test the learnable layer.


def _spatial_ops(d):
    ops = {}
    dims = [2 + i for i in range(d)]
    for a in range(d):
        for b in range(a + 1, d):
            for k in (1, 2, 3):
                ops[f"rot90_{a}{b}_k{k}"] = (
                    lambda t, a=a, b=b, k=k: torch.rot90(t, k, dims=(dims[a], dims[b]))
                )
    for a in range(d):
        ops[f"flip_{a}"] = lambda t, a=a: torch.flip(t, dims=(dims[a],))
    return ops


def _candidate_elements(gspace, d):
    """Group elements whose base-space action permutes a k^d grid exactly.

    Note the parametrisations differ per group: SO(2)/O(2) take radians, the
    cyclic/dihedral groups take an integer rotation index, and SO(3)/O(3) take
    Euler angles. Use isinstance, never substring matching on str(G) -- "O(2)"
    is a substring of "SO(2)".
    """
    G = gspace.fibergroup
    out = []
    quarter = [0.0, np.pi / 2, np.pi, 3 * np.pi / 2]

    def add(label, *args):
        try:
            out.append((label, G.element(*args)))
        except (ValueError, AssertionError):
            pass  # element not in this (discrete) group

    if d == 2:
        discrete = isinstance(G, (CyclicGroup, DihedralGroup))
        has_flip = isinstance(G, (O2, DihedralGroup))
        for i, ang in enumerate(quarter):
            if discrete:
                # rotation index; only exact when 90 degrees is a group element
                step = 2 * np.pi / G.rotation_order
                idx = ang / step
                if abs(idx - round(idx)) > 1e-9:
                    continue
                rot = int(round(idx))
            else:
                rot = ang
            add(f"rot{i}", (0, rot) if has_flip else rot)
            if has_flip:
                add(f"flip_rot{i}", (1, rot))
    else:
        has_inv = isinstance(G, O3)
        for axis in range(3):
            for i, ang in enumerate(quarter):
                xyz = [0.0, 0.0, 0.0]
                xyz[axis] = ang
                p = tuple(xyz)
                if has_inv:
                    add(f"rot_a{axis}_{i}", (0, p), "XYZ")
                    add(f"inv_a{axis}_{i}", (1, p), "XYZ")
                else:
                    add(f"rot_a{axis}_{i}", p, "XYZ")
    return out


def _residual(f, op, el, in_type, out_type):
    psi_in = torch.tensor(in_type.representation(el), dtype=f.dtype, device=f.device)
    psi_out = torch.tensor(out_type.representation(el), dtype=f.dtype, device=f.device)
    rhs = torch.einsum("qo,qjhw...,ji->oihw...", psi_out, f, psi_in)
    return ((op(f) - rhs).abs().max() / f.abs().max().clamp_min(1e-12)).item()


_PAIR_CACHE = {}


def constraint_pairs(name, tol=1e-5):
    """Discover (spatial op, group element) pairs from an exactly-equivariant oracle."""
    if name in _PAIR_CACHE:
        return _PAIR_CACHE[name]
    cfg = CONFIGS[name]
    # Vanilla escnn basis expansion: exactly equivariant by construction.
    model, in_type = build_model(cfg, learnable=False)
    torch.manual_seed(0)
    with torch.no_grad():
        model.weights.copy_(torch.randn(model.weights.shape, device=model.weights.device) * 0.3)
        f, _ = model.expand_parameters()
    ops, els = _spatial_ops(cfg["d"]), _candidate_elements(in_type.gspace, cfg["d"])
    pairs = []
    for op_name, op in ops.items():
        for el_name, el in els:
            if _residual(f, op, el, model.in_type, model.out_type) < tol:
                pairs.append((op_name, el_name))
    del model
    torch.cuda.empty_cache()
    _PAIR_CACHE[name] = pairs
    return pairs


def constraint_residual(model, name):
    """Max relative kernel-constraint residual over the discovered pairs."""
    cfg = CONFIGS[name]
    pairs = constraint_pairs(name)
    ops = _spatial_ops(cfg["d"])
    els = dict(_candidate_elements(model.in_type.gspace, cfg["d"]))
    with torch.no_grad():
        f, _ = model.expand_parameters()
        worst = max(
            _residual(f, ops[op_name], els[el_name], model.in_type, model.out_type)
            for op_name, el_name in pairs
        )
    return worst, len(pairs)


def capture(name, device="cuda"):
    cfg = CONFIGS[name]
    torch.manual_seed(0)
    model, in_type = build_model(cfg, learnable=True, device=device)
    set_deterministic_params(model, seed=0)
    model.train()
    x = make_input(cfg, in_type, device=device)

    _filter, _ = model.expand_parameters()
    out = model(x).tensor
    loss = out.square().mean()
    loss.backward()

    rec = {
        "filter": _filter.detach().float().cpu(),
        "out": out.detach().float().cpu(),
        "loss": loss.detach().float().cpu(),
    }
    for pname, p in sorted(model.named_parameters()):
        if p.grad is not None:
            rec[f"grad::{pname}"] = p.grad.detach().float().cpu()

    # The c^{jj'} matrices themselves, straight from the irrep mapping. Enumerate
    # the irrep pairs explicitly rather than reading irrepmap.c: that cache is a
    # side effect of the unfused code path and is legitimately empty once the
    # constant-map fusion bypasses per-pair reconstruction.
    for i, irrepmap in enumerate(get_irrepmaps(model)):
        rec[f"fts_out::{i}"] = irrepmap.fts_out.detach().float().cpu()
        rec[f"z::{i}"] = irrepmap.activation.z.detach().float().cpu()
        for key in sorted(irrep_pairs(model), key=str):
            c = irrepmap(*key)
            if c.numel():
                rec[f"c::{i}::{key}"] = c.detach().float().cpu()

    # Recorded as a fingerprint: for a perturbed (non-uniform) likelihood this is
    # *supposed* to be large, but it must be reproducible.
    resid, n_pairs = constraint_residual(model, name)
    rec["constraint_residual"] = torch.tensor(resid)
    rec["n_constraint_pairs"] = torch.tensor(n_pairs)

    del model
    torch.cuda.empty_cache()
    return rec


def compare(name, got, want, rtol, atol, verbose=False):
    """Compare two captured records. Returns list of failure strings.

    The criterion is max|a-b| relative to the *tensor's own scale*, not the
    elementwise torch.allclose test. The fused constant-map path is mathematically
    identical to the original but reassociates float32 sums, so individual
    near-zero entries can differ by more than rtol*|entry| while the tensor as a
    whole is accurate to ~1e-6. An elementwise test flags that as a regression; a
    scale-relative one measures what actually matters here.
    """
    failures = []
    missing = sorted(set(want) - set(got))
    extra = sorted(set(got) - set(want))
    if missing:
        failures.append(f"{name}: missing keys in current run: {missing[:5]}")
    if extra:
        failures.append(f"{name}: unexpected new keys: {extra[:5]}")

    worst = (0.0, None)
    for key in sorted(set(got) & set(want)):
        a, b = got[key], want[key]
        if a.shape != b.shape:
            failures.append(f"{name}/{key}: shape {tuple(a.shape)} != {tuple(b.shape)}")
            continue
        diff = (a - b).abs()
        scale = b.abs().max().clamp_min(1e-12)
        rel = (diff.max() / scale).item()
        if rel > worst[0]:
            worst = (rel, key)
        if not (rel <= rtol or diff.max().item() <= atol):
            failures.append(
                f"{name}/{key}: max abs diff {diff.max().item():.3e} "
                f"(rel-to-scale {rel:.3e} > {rtol:.1e}, tensor scale {scale.item():.3e})"
            )
    if verbose:
        print(f"    worst relative diff: {worst[0]:.3e} at {worst[1]}")
    return failures


def check_uniform_is_equivariant(names, tol=1e-4):
    """Goldens-independent invariant: a uniform likelihood must be exactly equivariant.

    ``fts_in`` is initialised to a uniform distribution over the group, for which the
    relaxed kernel constraint collapses back to the ordinary steerable one. So the
    learnable layer must then satisfy the kernel constraint to numerical precision.
    This catches a broken c^{jj'} construction even for irrep pairs that barely move
    the golden tensors.
    """
    failures = []
    for name in names:
        cfg = CONFIGS[name]
        # Fresh layer_ids: capture() already built these configs in this process.
        model, in_type = build_model(cfg, learnable=True, layer_id_offset=500)
        # Leave fts_in at its uniform initialisation; only randomise the weights.
        set_deterministic_params(model, seed=0, fts_scale=0.0)
        resid, n_pairs = constraint_residual(model, name)
        status = "PASS" if resid < tol else "FAIL"
        print(
            f"[{status}] {name}: uniform-likelihood kernel-constraint residual "
            f"{resid:.2e} over {n_pairs} (op, element) pairs"
        )
        if not (resid < tol):
            failures.append(f"{name}: uniform likelihood violates kernel constraint ({resid:.2e})")
        del model
        torch.cuda.empty_cache()
    return failures


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", action="store_true", help="write goldens instead of checking")
    ap.add_argument(
        "--reference",
        action="store_true",
        help="disable both fusion levels, i.e. run the original implementation "
        "(use together with --save so the goldens are a pre-optimisation baseline)",
    )
    ap.add_argument("-c", "--configs", nargs="*", default=TEST_CONFIGS)
    ap.add_argument("--rtol", type=float, default=2e-4)
    ap.add_argument("--atol", type=float, default=2e-5)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    if args.reference:
        import escnn2.basissampler_singleblock as sbs
        import escnn2.kernels.wignereckart_solver as wes

        sbs.FUSE_LEARNABLE_BASIS = False
        wes.FUSE_COEFF = False
        print("running the original (unfused) implementation")

    if args.save:
        goldens = {name: capture(name) for name in args.configs}
        torch.save(goldens, GOLDEN_PATH)
        print(f"saved goldens for {list(goldens)} -> {GOLDEN_PATH}")
        for name, rec in goldens.items():
            print(
                f"  {name:12s} filter{tuple(rec['filter'].shape)} "
                f"loss={rec['loss'].item():.6f} "
                f"constraint_resid={rec['constraint_residual'].item():.3e} "
                f"({len(rec)} tensors)"
            )
        return 0

    if not os.path.exists(GOLDEN_PATH):
        print(f"no goldens at {GOLDEN_PATH}; run with --save first")
        return 2

    goldens = torch.load(GOLDEN_PATH, weights_only=False)
    all_failures = []
    for name in args.configs:
        if name not in goldens:
            print(f"SKIP {name}: not in goldens")
            continue
        got = capture(name)
        failures = compare(name, got, goldens[name], args.rtol, args.atol, args.verbose)
        status = "PASS" if not failures else "FAIL"
        print(f"[{status}] {name}")
        for f in failures:
            print(f"    {f}")
        all_failures.extend(failures)

    print()
    all_failures.extend(check_uniform_is_equivariant([n for n in args.configs if n in goldens]))

    if all_failures:
        print(f"\n{len(all_failures)} mismatch(es)")
        return 1
    print("\nall configs match goldens")
    return 0


if __name__ == "__main__":
    sys.exit(main())
