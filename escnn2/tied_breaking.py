r"""Tie the size of a learnt layer's symmetry breaking to its equivariant part.

A learnable layer's kernel is linear in the likelihood's normalised Fourier coefficients ``fts_out``
(``escnn2/fused_basis.py``): with weights ``w``,

.. math::  K(w, \hat\lambda) = K_0(w) + A_w \hat\lambda_\perp,

where :math:`K_0` comes from the trivial coefficient (the likelihood's mean: the equivariant part) and
:math:`A_w \hat\lambda_\perp` from the others (the breaking). The breaking's size is (how far
:math:`\hat\lambda` is from uniform) x (the size of :math:`A_w`), and the second factor is free: the weights
can grow it while :math:`\lambda` stays near uniform, so the KL regulariser stays small and :math:`\lambda`
understates how much the layer breaks. With ``TIED_BREAKING = alpha``:

.. math::  K = K_0 + \alpha \, \|K_0\| \, A_w \hat\lambda_\perp / n(w), \qquad
           n(w)^2 = \tfrac1P \textstyle\sum_p \|A_w z_p\|^2,

with ``P`` fixed unit probe vectors :math:`z_p` in the non-trivial coefficients (so :math:`n(w)` estimates
:math:`\|A_w\|_F / \sqrt{F_\perp}`, the typical size of the breaking map). The breaking is then exactly zero
at uniform :math:`\lambda` and scales with :math:`\hat\lambda_\perp`, while scaling the weights only scales the
whole kernel (both parts alike). The tie is per layer (whole kernel norms), not per irrep pair: some pairs
(e.g. between different irreps in pointwise maps) have no equivariant part at all, and tying them
individually would forbid their breaking.

Implementation: the layer's own expansion is evaluated with injected coefficient vectors
(``fused_basis._inject_fts_out``, as the fused maps are measured), so it works for every expansion path
(basis-level, coefficient-level and direct-sum fusion, and the unfused one): ``2 + P`` expansions per
forward pass; with the fused maps each is one GEMM. Hooked into ``_RdConv.expand_parameters`` (R2Conv,
R3Conv and the grid attention layers), ``Linear.expand_parameters`` and the point convolutions'
``expand_probe_filter`` (point attention). Not into ``DepthwisePointKernel`` or the implicit kernels.

:func:`breaking_fraction` measures :math:`\|K - K_0\| / \|K\|` for any learnable layer, tied or not.
"""

from contextlib import ExitStack
from typing import Callable, List, Optional

import torch

from .fused_basis import _inject_fts_out, _materialise_fts_out, collect_irrepmaps

__all__ = ["TIED_BREAKING", "TIED_PROBES", "tied", "breaking_fraction"]

# None: off (the original layers). A float alpha: tie the breaking to alpha ||K_0||.
TIED_BREAKING: Optional[float] = None
# Number of fixed probe vectors for n(w).
TIED_PROBES: int = 4
_EPS = 1e-24          # inside the square roots of the norms (a gradient at zero kernels)


def _maps(module: torch.nn.Module):
    maps = getattr(module, "_tied_maps", None)
    if maps is None:
        maps = collect_irrepmaps(module)
        module._tied_maps = maps        # plain attribute: not a submodule, not in the state dict
    return maps


def _trivial_mask(im, like: torch.Tensor) -> torch.Tensor:
    mask = torch.zeros_like(like)
    for irrep in im.out_irreps:
        irrep = im.group.irrep(*irrep)
        if irrep.is_trivial():
            mask[im.psi_inds[irrep.id].to(like.device)] = 1.0
    return mask


def _probes(module, maps, n: int):
    """Fixed unit probe vectors (one list per probe, one vector per map), zero on the trivial coefficients."""
    key = (n, str(maps[0].fts_in.device))
    cache = getattr(module, "_tied_probes", None)
    if cache is not None and cache[0] == key:
        return cache[1]
    g = torch.Generator().manual_seed(1234)
    out = []
    for _ in range(n):
        vecs = []
        for im in maps:
            f = _materialise_fts_out(im)
            z = torch.randn(f.numel(), generator=g, dtype=torch.float32) * (1 - _trivial_mask(im, f.detach().cpu().float()))
            vecs.append(z.to(f.device))
        norm = torch.sqrt(sum(v.square().sum() for v in vecs)).clamp_min(1e-12)
        out.append([v / norm for v in vecs])
    module._tied_probes = (key, out)
    return out


def _evaluate(expand: Callable[[], torch.Tensor], maps, vecs) -> torch.Tensor:
    """``expand()`` with each map's ``fts_out`` replaced by a constant vector. The vectors are given the live
    ``fts_out``'s autograd history (``v + 0 * fts_out``, same value): with gradients enabled,
    ``IrrepsMapFourierBLact._needs_refresh`` would otherwise treat a history-less ``fts_out`` as stale and
    recompute it, overwriting the injected vector."""
    live = [im.fts_out for im in maps]
    with ExitStack() as stack:
        for im, v, f in zip(maps, vecs, live):
            v = v.to(f.dtype)
            stack.enter_context(_inject_fts_out(im, v + 0.0 * f if f.grad_fn is not None else v))
        return expand()


def _parts(module, expand):
    """``(K, K_0, maps)``: the kernel and its equivariant part (the trivial coefficients only)."""
    maps = _maps(module)
    K = expand()                                                    # refreshes fts_out if needed
    trivial = [(im.fts_out * _trivial_mask(im, im.fts_out)).detach() for im in maps]
    return K, _evaluate(expand, maps, trivial), maps


def tied(module: torch.nn.Module, expand: Callable[[], torch.Tensor]) -> torch.Tensor:
    """``expand()`` (a learnable layer's kernel), tied when ``TIED_BREAKING`` is set; unchanged otherwise or
    for layers without a likelihood."""
    alpha = TIED_BREAKING
    if alpha is None or not _maps(module):
        return expand()
    K, K0, maps = _parts(module, expand)
    n2 = torch.stack([_evaluate(expand, maps, z).float().square().sum() for z in _probes(module, maps, TIED_PROBES)]).mean()
    # eps-smoothed norms: a kernel that is exactly zero (e.g. a zero-initialised position kernel) would
    # otherwise give a 0/0 gradient (NaN) through ||K_0|| and n(w)
    breaking = (K - K0).float() / (n2 + _EPS).sqrt()
    return (K0.float() + alpha * (K0.float().square().sum() + _EPS).sqrt() * breaking).to(K.dtype)


@torch.no_grad()
def breaking_fraction(module: torch.nn.Module, expand: Callable[[], torch.Tensor]) -> float:
    """``||K - K_0|| / ||K||`` of the kernel ``expand()`` returns (tied or not)."""
    if not _maps(module):
        return 0.0
    if TIED_BREAKING is None:
        K, K0, _ = _parts(module, expand)
        return float((K - K0).norm() / K.norm().clamp_min(1e-12))
    # tied: K = K0 + breaking, K0 the untied equivariant part
    _, K0, _ = _parts(module, expand)
    K = tied(module, expand)
    return float((K - K0).norm() / K.norm().clamp_min(1e-12))
