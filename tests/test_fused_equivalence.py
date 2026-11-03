"""The fused constant-map paths agree with the original reconstruction (single conv layers).
Port of benchmarks/test_fused_equivalence.py, on any device.

For the same layer and parameters, each fusion level (out-of-place assembly, coeff-level, direct-sum,
basis-level) is compared with the original per-irrep-pair reconstruction: the expanded filter, the conv
output, the loss and every parameter gradient (weights and the likelihood's fts_in). Mathematically
identical, but float32 sums in a different order: agreement to roundoff, not bitwise.
"""

import pytest
import torch

import escnn2.basissampler_singleblock as sbs
import escnn2.kernels.wignereckart_solver as wes
from common import CONFIGS, build_model, make_input, set_deterministic_params
from _helpers import new_layer_id

MODES = {
    "original": dict(basis=False, coeff=False, assembly=False, ds=False),
    "out-of-place": dict(basis=False, coeff=False, assembly=True, ds=False),
    "coeff-fused": dict(basis=False, coeff=True, assembly=True, ds=False),
    "direct-sum": dict(basis=False, coeff=True, assembly=True, ds=True),
    "basis-fused": dict(basis=True, coeff=True, assembly=True, ds=True),
}
CONFIG_NAMES = ["o2_small", "so2_small", "d8_small", "so3_small",
                pytest.param("o2_profile", marks=pytest.mark.slow), pytest.param("so3_profile", marks=pytest.mark.slow)]


def run_once(name, mode, device):
    sbs.FUSE_LEARNABLE_BASIS = MODES[mode]["basis"]
    wes.FUSE_COEFF = MODES[mode]["coeff"]
    sbs.OUT_OF_PLACE_ASSEMBLY = MODES[mode]["assembly"]
    sbs.FUSE_DIRECT_SUM = MODES[mode]["ds"]
    cfg = CONFIGS[name]
    model, in_type = build_model(cfg, learnable=True, device=device, layer_id_offset=new_layer_id())
    set_deterministic_params(model, seed=0)
    model.train()
    x = make_input(cfg, in_type, device=device)
    filt, _ = model.expand_parameters()
    out = model(x).tensor
    loss = out.square().mean()
    loss.backward()
    rec = {"filter": filt.detach().double().cpu(), "out": out.detach().double().cpu(),
           "loss": loss.detach().double().cpu()}
    for pname, p in sorted(model.named_parameters()):
        if p.grad is not None:
            rec[f"grad::{pname}"] = p.grad.detach().double().cpu()
    return rec


@pytest.fixture(scope="module")
def references():
    return {}


@pytest.mark.parametrize("mode", ["out-of-place", "coeff-fused", "direct-sum", "basis-fused"])
@pytest.mark.parametrize("name", CONFIG_NAMES)
def test_fused_matches_original(name, mode, device, references):
    if name not in references:
        references[name] = run_once(name, "original", device)
    ref = references[name]
    got = run_once(name, mode, device)
    assert got.keys() == ref.keys()
    errs = {k: ((got[k] - ref[k]).abs().max() / ref[k].abs().max().clamp_min(1e-30)).item() for k in ref}
    worst = max(errs, key=errs.get)
    assert errs[worst] <= 1e-5, f"worst rel err {errs[worst]:.2e} at {worst}"
