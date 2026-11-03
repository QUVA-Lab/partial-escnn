"""Learnable R2Conv / R3Conv: exact equivariance at uniform λ, relaxed equivariance otherwise, shared
likelihoods by layer id, automatic layer ids. (The layer-level counterpart of experiments/2dtest.py and
3dtest.py, which only time forward/backward passes.)"""

import numpy as np
import pytest
import torch
from escnn.nn import FieldType, GeometricTensor

from escnn2 import gspaces as g2
from escnn2.r2convolution import R2Conv
from escnn2.r3convolution import R3Conv
from _helpers import grad_nonzero, grid_equivariance_error, maps_of, randomise

Q = np.pi / 2
_Z, _X = np.array([0, 0, 1.0]), np.array([1.0, 0, 0])
# group: (gspace, conv, grid dimension, elements that map the grid onto itself)
CASES = {
    "SO2": (lambda: g2.rot2dOnR2(-1), R2Conv, 2, [(Q,), (2 * Q,)]),
    "O2": (lambda: g2.flipRot2dOnR2(-1), R2Conv, 2, [((0, Q),), ((1, 0.0),), ((1, Q),)]),
    "C8": (lambda: g2.rot2dOnR2(8), R2Conv, 2, [(2,), (4,)]),
    "D4": (lambda: g2.flipRot2dOnR2(4), R2Conv, 2, [((0, 1),), ((1, 0),)]),
    "SO3": (g2.rot3dOnR3, R3Conv, 3, [(Q * _Z, "EV"), (Q * _X, "EV")]),
    "O3": (g2.flipRot3dOnR3, R3Conv, 3, [((0, Q * _Z), "EV"), ((1, np.zeros(3)), "EV")]),
}


def layer(group, lid, layer_id=None, kernel_size=5):
    mk, cls, dim, _ = CASES[group]
    gs = mk()
    irr = [gs.irrep(*i) for i in gs.fibergroup.bl_irreps(2)][:3]
    in_t = FieldType(gs, [gs.trivial_repr] + irr[1:2])
    out_t = FieldType(gs, irr * 2)
    return cls(in_t, out_t, kernel_size=kernel_size, padding=kernel_size // 2, learnable_eq=True,
               layer_id=lid() if layer_id is None else layer_id, L=2, L_out=4)


def errors(conv, group):
    _, _, dim, elements = CASES[group]
    G = conv.in_type.fibergroup
    size = 11 if dim == 2 else 7
    x = GeometricTensor(torch.randn((2, conv.in_type.size) + (size,) * dim), conv.in_type)
    conv.train()     # eval() caches the expanded filter on the train -> eval transition: rebuild it
    conv.eval()
    with torch.no_grad():
        return [grid_equivariance_error(conv, x, G.element(*e)) for e in elements]


@pytest.mark.parametrize("group", list(CASES))
def test_exact_at_uniform_relaxed_otherwise(group, lid):
    conv = layer(group, lid)
    assert max(errors(conv, group)) < 1e-4, "uniform λ: equivariant under the grid symmetries"
    randomise(conv, 0.5)
    assert max(errors(conv, group)) > 1e-3, "non-uniform λ: not equivariant"


@pytest.mark.parametrize("group", ["O2", "SO3"])
def test_training_step_reaches_likelihood(group, lid):
    conv = layer(group, lid)
    randomise(conv, 0.2)
    dim = CASES[group][2]
    y = conv(GeometricTensor(torch.randn((2, conv.in_type.size) + (7,) * dim), conv.in_type)).tensor
    y.square().mean().backward()
    assert grad_nonzero(conv.weights)
    assert all(grad_nonzero(m._leaf()) for m in maps_of(conv))


def test_shared_layer_id_shares_likelihood(lid):
    shared = lid()
    a, b, c = layer("O2", lid, shared), layer("O2", lid, shared), layer("O2", lid)
    assert maps_of(a) and maps_of(a)[0] is maps_of(b)[0], "same layer_id: one likelihood"
    assert maps_of(c)[0] is not maps_of(a)[0], "different layer_id: separate likelihoods"


def test_automatic_layer_ids_increment():
    mk, cls, _, _ = CASES["SO2"]
    gs = mk()
    t = FieldType(gs, [gs.trivial_repr, gs.irrep(1)])
    convs = [cls(t, t, kernel_size=3, padding=1, learnable_eq=True, L=2, L_out=2) for _ in range(2)]
    assert convs[1].layer_id == convs[0].layer_id + 1
    assert maps_of(convs[0])[0] is not maps_of(convs[1])[0]


def test_fixed_layer_has_no_likelihood():
    gs = g2.flipRot2dOnR2(-1)
    t = FieldType(gs, [gs.trivial_repr, gs.irrep(1, 1)])
    conv = R2Conv(t, t, kernel_size=3, padding=1)
    assert not maps_of(conv)
    assert max(errors(conv, "O2")) < 1e-4
