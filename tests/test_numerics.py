"""Numerical regression against benchmarks/goldens.pt, and the exact kernel constraint at uniform λ.
Port of benchmarks/test_numerics.py (which also writes the goldens: ``python test_numerics.py --save``).

For every config, with fixed parameters and input: the expanded filter, the conv output, d(loss)/d(weights),
d(loss)/d(fts_in), the raw c^{jj'} matrices, fts_out and z must match the goldens (relative to each tensor's
scale: the fused paths reassociate float32 sums). Independently of the goldens, a uniform likelihood must
satisfy the steerable kernel constraint exactly, checked on (grid permutation, group element) pairs that a
vanilla escnn conv identifies.
"""

import os

import numpy as np
import pytest
import torch
from escnn.group import CyclicGroup, DihedralGroup, O2, O3

from common import CONFIGS, build_model, get_irrepmaps, make_input, set_deterministic_params
from escnn2.kernels.wignereckart_solver import LearnableRestrictedWignerEckartBasis, LearnableWignerEckartBasis
from _helpers import new_layer_id

GOLDEN_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "benchmarks", "goldens.pt")
CONFIG_NAMES = ["o2_small", "so2_small", "d8_small", "so3_small", pytest.param("o2_profile", marks=pytest.mark.slow)]
RTOL, ATOL = 2e-4, 2e-5
# The goldens were saved by benchmarks/test_numerics.py, which leaves cuDNN's TF32 on (PyTorch's default), so the
# convolution output carries TF32 rounding (~3e-4 of its scale against an fp32 conv, on the CPU and the GPU alike).
OUT_RTOL = 1e-3


def irrep_pairs(model):
    """All (j_basis, j_cg) irrep pairs the layer's mapping is queried with."""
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


def spatial_ops(d):
    """90-degree rotations and flips of a k^d grid (exact permutations of the grid points)."""
    ops, dims = {}, [2 + i for i in range(d)]
    for a in range(d):
        for b in range(a + 1, d):
            for k in (1, 2, 3):
                ops[f"rot90_{a}{b}_k{k}"] = lambda t, a=a, b=b, k=k: torch.rot90(t, k, dims=(dims[a], dims[b]))
    for a in range(d):
        ops[f"flip_{a}"] = lambda t, a=a: torch.flip(t, dims=(dims[a],))
    return ops


def candidate_elements(gspace, d):
    """Group elements whose base-space action permutes a k^d grid exactly."""
    G = gspace.fibergroup
    out = []
    quarter = [0.0, np.pi / 2, np.pi, 3 * np.pi / 2]

    def add(label, *args):
        try:
            out.append((label, G.element(*args)))
        except (ValueError, AssertionError):
            pass  # not an element of this (discrete) group

    if d == 2:
        discrete = isinstance(G, (CyclicGroup, DihedralGroup))
        has_flip = isinstance(G, (O2, DihedralGroup))
        for i, ang in enumerate(quarter):
            if discrete:
                idx = ang / (2 * np.pi / G.rotation_order)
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
                if has_inv:
                    add(f"rot_a{axis}_{i}", (0, tuple(xyz)), "XYZ")
                    add(f"inv_a{axis}_{i}", (1, tuple(xyz)), "XYZ")
                else:
                    add(f"rot_a{axis}_{i}", tuple(xyz), "XYZ")
    return out


def residual(f, op, el, in_type, out_type):
    psi_in = torch.tensor(in_type.representation(el), dtype=f.dtype, device=f.device)
    psi_out = torch.tensor(out_type.representation(el), dtype=f.dtype, device=f.device)
    rhs = torch.einsum("qo,qjhw...,ji->oihw...", psi_out, f, psi_in)
    return ((op(f) - rhs).abs().max() / f.abs().max().clamp_min(1e-12)).item()


_PAIRS = {}


def constraint_pairs(name, device, tol=1e-5):
    """(spatial op, element) pairs under which a vanilla (exactly equivariant) escnn kernel is invariant."""
    if name not in _PAIRS:
        cfg = CONFIGS[name]
        model, in_type = build_model(cfg, learnable=False, device=device)
        with torch.no_grad():
            model.weights.copy_(torch.randn(model.weights.shape, generator=torch.Generator().manual_seed(0))
                                .to(model.weights) * 0.3)
            f, _ = model.expand_parameters()
        ops, els = spatial_ops(cfg["d"]), candidate_elements(in_type.gspace, cfg["d"])
        _PAIRS[name] = [(o, e) for o, op in ops.items() for e, el in els
                        if residual(f, op, el, model.in_type, model.out_type) < tol]
    return _PAIRS[name]


def constraint_residual(model, name, device):
    cfg = CONFIGS[name]
    pairs = constraint_pairs(name, device)
    ops = spatial_ops(cfg["d"])
    els = dict(candidate_elements(model.in_type.gspace, cfg["d"]))
    with torch.no_grad():
        f, _ = model.expand_parameters()
        return max(residual(f, ops[o], els[e], model.in_type, model.out_type) for o, e in pairs), len(pairs)


def capture(name, device):
    cfg = CONFIGS[name]
    torch.manual_seed(0)
    model, in_type = build_model(cfg, learnable=True, device=device, layer_id_offset=new_layer_id())
    set_deterministic_params(model, seed=0)
    model.train()
    x = make_input(cfg, in_type, device=device)
    filt, _ = model.expand_parameters()
    out = model(x).tensor
    loss = out.square().mean()
    loss.backward()
    rec = {"filter": filt.detach().float().cpu(), "out": out.detach().float().cpu(), "loss": loss.detach().float().cpu()}
    for pname, p in sorted(model.named_parameters()):
        if p.grad is not None:
            rec[f"grad::{pname}"] = p.grad.detach().float().cpu()
    for i, irrepmap in enumerate(get_irrepmaps(model)):
        rec[f"fts_out::{i}"] = irrepmap.fts_out.detach().float().cpu()
        rec[f"z::{i}"] = irrepmap.activation.z.detach().float().cpu()
        for key in sorted(irrep_pairs(model), key=str):
            c = irrepmap(*key)
            if c.numel():
                rec[f"c::{i}::{key}"] = c.detach().float().cpu()
    resid, n_pairs = constraint_residual(model, name, device)
    rec["constraint_residual"] = torch.tensor(resid)       # a fingerprint: large for non-uniform λ, but reproducible
    rec["n_constraint_pairs"] = torch.tensor(n_pairs)
    return rec


@pytest.fixture(scope="module")
def goldens():
    if not os.path.exists(GOLDEN_PATH):
        pytest.skip(f"no goldens at {GOLDEN_PATH} (cd benchmarks && python test_numerics.py --save)")
    return torch.load(GOLDEN_PATH, weights_only=False)


@pytest.mark.parametrize("name", CONFIG_NAMES)
def test_matches_goldens(name, goldens, device):
    if name not in goldens:
        pytest.skip(f"{name} not in the goldens")
    got, want = capture(name, device), goldens[name]
    assert set(got) == set(want), f"missing {sorted(set(want) - set(got))[:5]}, new {sorted(set(got) - set(want))[:5]}"
    failures = []
    for key in sorted(want):
        a, b = got[key], want[key]
        assert a.shape == b.shape, f"{key}: shape {tuple(a.shape)} != {tuple(b.shape)}"
        diff = (a - b).abs().max().item()
        rel = diff / b.abs().max().clamp_min(1e-12).item()
        if not (rel <= (OUT_RTOL if key == "out" else RTOL) or diff <= ATOL):
            failures.append(f"{key}: max abs diff {diff:.3e}, relative to the tensor's scale {rel:.3e}")
    assert not failures, "\n".join(failures)


@pytest.mark.parametrize("name", CONFIG_NAMES)
def test_uniform_likelihood_satisfies_kernel_constraint(name, device):
    model, _ = build_model(CONFIGS[name], learnable=True, device=device, layer_id_offset=new_layer_id())
    set_deterministic_params(model, seed=0, fts_scale=0.0)    # fts_in stays uniform; random weights
    resid, n_pairs = constraint_residual(model, name, device)
    assert n_pairs > 0
    assert resid < 1e-4, f"residual {resid:.2e} over {n_pairs} (op, element) pairs"
