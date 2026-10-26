"""Nesting loss (experiments/util.py::get_nesting_loss, CLI --nest).

    cd benchmarks
    python test_nesting.py

1. layer_equivariance: eq = 1 for uniform likelihoods; lambda_equivariance is its product;
   an ElementBank's precomputed translations give the same eq as the elements themselves
2. the loss: zero for uniform layers and when a later layer breaks more (breaking is free);
   positive when a later layer is more symmetric than the previous one (a regain)
3. gradients reach the later layer only (the previous one is detached)
4. optimisation (elements from get_nesting_loss's bank of 256): after a peaked, asymmetric layer, a later layer pulled towards uniform (the
   KL to uniform, standing in for a task that prefers equivariance) regains symmetry without
   the loss; with it (fresh random elements per step) it ends nested, eq_1(h) <= eq_0(h) on a
   fixed set of elements it never saw, and at the boundary rather than far past it; the
   earlier layer is unchanged. (On the nesting loss alone Adam overshoots: its normalised
   steps carry on past the point where the hinge reaches zero, and nothing pulls back.)
O(3), SO(3), O(2) and SO(2), grid likelihood, L 2, L_out 4.
"""

import os
import sys

import numpy as np
import torch

import common  # noqa: F401  (sets up sys.path)
from escnn.group import o2_group, o3_group, so2_group, so3_group
from escnn2.kernels.irreps_mapping import IrrepsMapFourierBLact, _RECOMPUTE_FT

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments"))
from util import ElementBank, get_nesting_loss, lambda_equivariance, layer_equivariance, sample_elements  # noqa: E402

torch.manual_seed(0)
_LID = [41000]


class Checker:
    def __init__(self):
        self.ok = True

    def __call__(self, cond, label, detail=""):
        print(f"  [{'PASS' if cond else 'FAIL'}] {label}{': ' + detail if detail else ''}")
        self.ok &= bool(cond)


def pair(G):
    """Two irrep maps with consecutive layer ids (layer 0, layer 1), uniform likelihoods."""
    _LID[0] += 10
    return [IrrepsMapFourierBLact(_LID[0] + i, G, L=2, L_out=4) for i in range(2)]


def refresh(maps):
    for m in maps:
        _RECOMPUTE_FT[m] = True
        m._refresh_fts()


def peak(m, scale):
    with torch.no_grad():
        leaf = m._leaf()
        leaf.copy_(scale * torch.randn_like(leaf))


def run(chk, name, G):
    print(f"--- {name}")
    rng = np.random.default_rng(0)
    H = sample_elements(name, 64, np.random.default_rng(123))      # fixed evaluation set

    maps = pair(G)
    refresh(maps)
    eq = layer_equivariance(maps, H)
    chk(all(float((e - 1).abs().max()) < 1e-5 for _, e in eq), "1. uniform: eq = 1",
        f"max |eq - 1| {max(float((e - 1).abs().max()) for _, e in eq):.1e}")
    peak(maps[0], 0.1)
    peak(maps[1], 0.1)
    refresh(maps)
    eq = layer_equivariance(maps, H)
    prod = lambda_equivariance(maps, H)
    chk(torch.allclose(prod, eq[0][1] * eq[1][1]), "1. lambda_equivariance = product of layer_equivariance")
    bank = ElementBank(name, n=32, seed=5)
    idx = np.array([3, 17, 30])
    via_bank = layer_equivariance(maps, translations=bank.translations(idx))
    direct = layer_equivariance(maps, [bank.elements[i] for i in idx])
    err = max(float((a[1] - b[1]).abs().max()) for a, b in zip(via_bank, direct))
    chk(err < 1e-5, "1. ElementBank translations = direct ones", f"max diff {err:.1e}")

    maps = pair(G)
    refresh(maps)
    chk(float(get_nesting_loss(maps, name, 16, rng)) < 1e-6, "2. both uniform: loss 0")
    peak(maps[1], 0.1)                                             # later layer breaks, earlier uniform
    refresh(maps)
    chk(float(get_nesting_loss(maps, name, 16, rng)) < 1e-6, "2. later layer breaks more: loss 0")
    maps = pair(G)
    peak(maps[0], 0.1)                                             # earlier breaks, later (nearly) uniform: regain
    # exactly uniform lambda is the maximum of eq(h), so the loss has no gradient there (in 3D the
    # grid fit leaves it a hair off uniform); start the later layer slightly off, as after any update
    peak(maps[1], 0.01)
    refresh(maps)
    loss = get_nesting_loss(maps, name, 16, rng)
    chk(float(loss) > 0.05, "2. later layer more symmetric: loss > 0", f"{float(loss):.3f}")

    loss.backward()
    g0, g1 = maps[0]._leaf().grad, maps[1]._leaf().grad
    chk(g0 is None or float(g0.abs().max()) == 0, "3. no gradient to the earlier layer")
    chk(g1 is not None and float(g1.abs().max()) > 0, "3. gradient to the later layer",
        f"|grad| {float(g1.abs().max()) if g1 is not None else 0:.2e}")

    # 4. optimisation: a pull towards symmetry (the KL to uniform, standing in for a task that
    # prefers equivariance) on the later layer, with and without the nesting loss
    def train(w_nest):
        torch.manual_seed(1)
        r = np.random.default_rng(0)
        maps = pair(G)
        peak(maps[0], 0.1)
        ref0 = maps[0]._leaf().detach().clone()
        opt = torch.optim.Adam([maps[1]._leaf()], lr=0.05)
        for _ in range(150):
            refresh(maps)
            loss = 0.1 * maps[1].kl_divergence(None).squeeze()
            if w_nest:
                loss = loss + w_nest * get_nesting_loss(maps, name, 8, r)
            opt.zero_grad()
            loss.backward()
            opt.step()
        refresh(maps)
        with torch.no_grad():
            e0, e1 = (e for _, e in layer_equivariance(maps, H))
        return (float((e1 - e0).clamp(min=0).max()), float((e0 - e1).mean()),
                torch.equal(maps[0]._leaf().detach(), ref0))

    free, _, _ = train(0.0)
    regain, gap, same = train(1.0)
    chk(free > 0.05, "4. without the loss the later layer regains symmetry", f"max regain {free:.3f}")
    chk(regain < 0.03, "4. with it: nested on unseen elements", f"max regain {regain:.3f}")
    chk(gap < 0.1, "4. ... and stays at the boundary (as symmetric as allowed)", f"mean eq_0 - eq_1 {gap:.3f}")
    chk(same, "4. the earlier layer is unchanged")

if __name__ == "__main__":
    chk = Checker()
    run(chk, "O3", o3_group())
    run(chk, "SO3", so3_group())
    run(chk, "O2", o2_group())
    run(chk, "SO2", so2_group())
    print("ALL PASS" if chk.ok else "SOME FAILED")
    sys.exit(0 if chk.ok else 1)
