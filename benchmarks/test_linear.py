"""Learnable steerable linear maps (escnn2.linear.Linear, learnable_eq=True).

    cd benchmarks
    python test_linear.py

1. the fused basis map is measured once and reused: later expansions are fast (the sampling point
   is one buffer; a fresh zeros(1, 1) per call rebuilt the map on every forward pass)
2. fused and unfused (FUSE_LEARNABLE_BASIS = False) give the same output and gradients, with a
   non-uniform likelihood
3. at the uniform start the map is exactly equivariant (O(3))
"""

import sys
import time

import numpy as np
import torch
from scipy.spatial.transform import Rotation

import common  # noqa: F401  (sets up sys.path)
import escnn2.basissampler_singleblock as bsb
from escnn.group import directsum, o3_group
from escnn.gspaces import no_base_space
from escnn.nn import FieldType, GeometricTensor
from escnn2.kernels.irreps_mapping import IrrepsMapFourierBLact, _RECOMPUTE_FT
from escnn2.linear import Linear

torch.manual_seed(0)


class Checker:
    def __init__(self):
        self.ok = True

    def __call__(self, cond, label, detail=""):
        print(f"  [{'PASS' if cond else 'FAIL'}] {label}{': ' + detail if detail else ''}")
        self.ok &= bool(cond)


def randomise(lin, scale=0.2):
    with torch.no_grad():
        for m in lin.modules():
            if isinstance(m, IrrepsMapFourierBLact):
                m._leaf().add_(scale * torch.randn_like(m._leaf()))
                _RECOMPUTE_FT[m] = True


if __name__ == "__main__":
    chk = Checker()
    G = o3_group()
    gs = no_base_space(G)
    field = directsum([G.irrep(0, 0), G.irrep(1, 1), G.irrep(1, 0)])
    t = FieldType(gs, [field] * 6)
    x = torch.randn(32, t.size)

    lin = Linear(t, t, learnable_eq=True, layer_id=62000, L=2, L_out=4)
    randomise(lin)
    times = []
    for _ in range(4):
        t0 = time.perf_counter()
        lin.expand_parameters()
        times.append(time.perf_counter() - t0)
    chk(max(times[1:]) < 0.05 * times[0], "1. the fused map is built once and reused",
        "ms per call " + ", ".join(f"{v * 1e3:.1f}" for v in times))

    y = lin(GeometricTensor(x, t)).tensor
    y.square().sum().backward()
    g = lin.weights.grad.clone()
    lin.weights.grad = None
    bsb.FUSE_LEARNABLE_BASIS = False
    try:
        y_ref = lin(GeometricTensor(x, t)).tensor
        y_ref.square().sum().backward()
        g_ref = lin.weights.grad.clone()
    finally:
        bsb.FUSE_LEARNABLE_BASIS = True
    e_y = float((y - y_ref).abs().max() / y_ref.abs().max())
    e_g = float((g - g_ref).abs().max() / g_ref.abs().max())
    chk(e_y < 1e-5 and e_g < 1e-4, "2. fused = unfused (output, gradients)", f"{e_y:.1e}, {e_g:.1e}")

    lin = Linear(t, t, learnable_eq=True, layer_id=62010, L=2, L_out=4)
    rv = Rotation.random(random_state=3).as_rotvec()
    g = G.element((1, rv), param="EV")
    R = torch.as_tensor(t.representation(g), dtype=x.dtype)
    a = lin(GeometricTensor(x @ R.T, t)).tensor
    b = lin(GeometricTensor(x, t)).tensor @ R.T
    e = float((a - b).abs().max() / b.abs().max())
    chk(e < 1e-5, "3. equivariant at the uniform start", f"{e:.1e}")
    print("ALL PASS" if chk.ok else "SOME FAILED")
    sys.exit(0 if chk.ok else 1)
