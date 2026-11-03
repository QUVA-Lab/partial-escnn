"""Learnable steerable linear maps (escnn2.linear.Linear, learnable_eq=True). Port of benchmarks/test_linear.py."""

import pytest
import torch
from escnn.group import directsum, o3_group
from escnn.gspaces import no_base_space
from escnn.nn import FieldType, GeometricTensor
from scipy.spatial.transform import Rotation

import escnn2.basissampler_singleblock as bsb
from escnn2.linear import Linear
from _helpers import randomise, rel


@pytest.fixture(scope="module")
def ftype():
    G = o3_group()
    field = directsum([G.irrep(0, 0), G.irrep(1, 1), G.irrep(1, 0)])
    return FieldType(no_base_space(G), [field] * 6)


def test_fused_map_built_once(ftype, lid, monkeypatch):
    """The fused basis map is measured once and reused (the sampling point is one buffer; a fresh
    zeros(1, 1) per call once rebuilt the map on every forward pass). The script times the calls;
    here the builds are counted, which does not depend on the machine's load."""
    builds = []
    for name in ("build_fused_basis", "build_fused_direct_sum"):
        orig = getattr(bsb, name)
        monkeypatch.setattr(bsb, name, lambda *a, _orig=orig, **k: builds.append(1) or _orig(*a, **k))
    lin = Linear(ftype, ftype, learnable_eq=True, layer_id=lid(), L=2, L_out=4)
    randomise(lin, 0.2)
    lin.expand_parameters()
    first = len(builds)
    for _ in range(3):
        randomise(lin, 0.2)
        lin.expand_parameters()
    assert first > 0 and len(builds) == first, f"{first} builds on the first call, {len(builds) - first} later"


def test_fused_equals_unfused(ftype, lid):
    lin = Linear(ftype, ftype, learnable_eq=True, layer_id=lid(), L=2, L_out=4)
    randomise(lin, 0.2)
    x = torch.randn(32, ftype.size)
    results = []
    for fused in (True, False):
        bsb.FUSE_LEARNABLE_BASIS = fused
        lin.weights.grad = None
        y = lin(GeometricTensor(x, ftype)).tensor
        y.square().sum().backward()
        results.append((y.detach(), lin.weights.grad.clone()))
    (y, g), (y_ref, g_ref) = results
    assert rel(y, y_ref) < 1e-5
    assert rel(g, g_ref) < 1e-4


def test_equivariant_at_uniform_start(ftype, lid):
    lin = Linear(ftype, ftype, learnable_eq=True, layer_id=lid(), L=2, L_out=4)
    G = ftype.fibergroup
    x = torch.randn(32, ftype.size)
    g = G.element((1, Rotation.random(random_state=3).as_rotvec()), param="EV")
    R = torch.as_tensor(ftype.representation(g), dtype=x.dtype)
    a = lin(GeometricTensor(x @ R.T, ftype)).tensor
    b = lin(GeometricTensor(x, ftype)).tensor @ R.T
    assert float((a - b).abs().max() / b.abs().max()) < 1e-5
