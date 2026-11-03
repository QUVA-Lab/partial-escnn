"""Small helpers shared by the test modules."""

import itertools

import numpy as np
import torch
from escnn.nn import GeometricTensor
from scipy.spatial.transform import Rotation

from escnn2.kernels.irreps_mapping import IrrepsMapFourierBLact, _RECOMPUTE_FT

# Layer ids: far above anything the networks derive from `iteration` (100 * iteration + < 100) and
# 1000 apart, so automatic ids (max + 1) and ids derived from a block (base + 1, base + 101) never
# reach the next one. A fresh block also starts at layer index 0 (layer_id % 100 % 10).
_LID = itertools.count(10_000_000, 1000)
_ITERATION = itertools.count(5000)


def new_layer_id():
    """An unused layer id. Irrep maps and bases are cached process-wide on the layer id."""
    return next(_LID)


def new_iteration():
    """An unused network ``iteration`` (the networks derive their layer ids from it)."""
    return next(_ITERATION)


def maps_of(module):
    """The distinct irrep maps (learnt likelihoods) of a module, in order."""
    return list(dict.fromkeys(m for m in module.modules() if isinstance(m, IrrepsMapFourierBLact)))


def randomise(module, scale=0.3, generator=None):
    """Add noise to every likelihood's leaf parameter (a non-uniform λ) and mark it dirty."""
    with torch.no_grad():
        for m in maps_of(module):
            leaf = m._leaf()
            noise = torch.randn(leaf.shape, generator=generator) if generator is not None else torch.randn_like(leaf)
            leaf.add_(scale * noise.to(leaf))
            _RECOMPUTE_FT[m] = True


def refresh(m):
    """Force the normalisation of one irrep map to run now."""
    _RECOMPUTE_FT[m] = True
    m._refresh_fts()
    return m.fts_out


def rel(a, b, floor=1e-12):
    """max |a - b| relative to the larger of the two tensors' scales."""
    a, b = torch.as_tensor(a).detach(), torch.as_tensor(b).detach()
    scale = max(a.abs().max().item(), b.abs().max().item(), floor)
    return (a - b).abs().max().item() / scale


def o3_element(G, rng, flip=None):
    """A random element of SO(3) or O(3) (random reflection unless ``flip`` is given)."""
    rv = Rotation.random(random_state=int(rng.integers(1 << 30))).as_rotvec()
    if G.name.startswith("O"):
        f = int(rng.integers(2)) if flip is None else int(flip)
        return G.element((f, rv), param="EV")
    return G.element(rv, param="EV")


def point_equivariance_error(layer, gs, g, pos, x, edge_index, call=None):
    """Relative error of layer(g x, g pos) against g layer(x, pos) for a point layer."""
    call = call or (lambda m, xx, ei, _p: m(xx, ei).tensor)
    in_t, out_t = layer.in_type, layer.out_type
    M = torch.as_tensor(gs.basespace_action(g), dtype=pos.dtype)
    y = call(layer, GeometricTensor(x, in_t, pos), edge_index, pos)
    xg = x @ torch.as_tensor(in_t.representation(g), dtype=x.dtype).T
    yg = call(layer, GeometricTensor(xg, in_t, pos @ M.T), edge_index, pos @ M.T)
    ref = y @ torch.as_tensor(out_t.representation(g), dtype=y.dtype).T
    return float((yg - ref).abs().max() / ref.abs().max())


def radius_graph(pos, r):
    return torch.nonzero(torch.cdist(pos, pos) < r).T.contiguous()


def grid_equivariance_error(layer, x, g):
    """Relative error of layer(g x) against g layer(x) for a grid layer (g maps the grid onto itself)."""
    y = layer(x)
    yg = layer(x.transform(g))
    ref = y.transform(g)
    return float((yg.tensor - ref.tensor).abs().max() / ref.tensor.abs().max())


def all_finite(t):
    return bool(torch.isfinite(torch.as_tensor(t).detach().float()).all())


def grad_nonzero(p):
    return p.grad is not None and float(p.grad.abs().max()) > 0


def aux_losses(irrepmaps):
    """experiments/util.py get_kl_loss + get_shift_loss (as 0-dim tensors)."""
    by_id = {im.layer_id: im for im in irrepmaps}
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
