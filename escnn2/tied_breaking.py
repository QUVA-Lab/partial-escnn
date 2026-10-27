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
(basis-level, coefficient-level and direct-sum fusion, and the unfused one): one expansion vectorised with
``torch.func.vmap`` over ``2 + P`` coefficient vectors -- the trivial part of ``fts_out`` (``K_0``), its
non-trivial part (the breaking ``A_w lambda_perp``, computed directly) and the probes (``TIED_BATCHED``;
falls back to separate expansions if vmap fails). Hooked into ``_RdConv.expand_parameters`` (R2Conv,
R3Conv and the grid attention layers), ``Linear.expand_parameters`` and the point convolutions'
``expand_probe_filter`` (point attention). Not into ``DepthwisePointKernel`` or the implicit kernels.

:func:`breaking_fraction` measures :math:`\|K - K_0\| / \|K\|` for any learnable layer, tied or not.
"""

import warnings
from contextlib import ExitStack, contextmanager
from typing import Callable, List, Optional

import torch

from .fused_basis import _inject_fts_out, _materialise_fts_out, collect_irrepmaps
from .kernels.irreps_mapping import _NO_REFRESH

__all__ = ["TIED_BREAKING", "TIED_PROBES", "TIED_BATCHED", "tied", "breaking_fraction"]

# None: off (the original layers). A float alpha: tie the breaking to alpha ||K_0||.
TIED_BREAKING: Optional[float] = None
# Number of fixed probe vectors for n(w).
TIED_PROBES: int = 4
_EPS = 1e-24          # inside the square roots of the norms (a gradient at zero kernels)
# Evaluate the equivariant part and the probes in one torch.func.vmap'ed expansion (False: one by one).
TIED_BATCHED: bool = True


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


@contextmanager
def _injected(maps, vecs):
    """Each map's ``fts_out`` replaced by a vector (or a vmapped batch of vectors) for the duration; the maps
    are held in ``irreps_mapping._NO_REFRESH`` so ``_needs_refresh`` cannot overwrite the injected value (with
    gradients enabled it would treat a vector without autograd history as stale)."""
    with ExitStack() as stack:
        for im, v in zip(maps, vecs):
            stack.enter_context(_inject_fts_out(im, v))
            _NO_REFRESH.add(im)
            stack.callback(_NO_REFRESH.discard, im)
        yield


def _evaluate(expand: Callable[[], torch.Tensor], maps, vecs) -> torch.Tensor:
    """``expand()`` with each map's ``fts_out`` replaced by a constant vector."""
    with _injected(maps, [v.to(im.fts_out.dtype) for im, v in zip(maps, vecs)]):
        return expand()


def _evaluate_many(expand: Callable[[], torch.Tensor], maps, batch) -> torch.Tensor:
    """``expand()`` for several coefficient settings at once: ``batch`` is one ``(B, F_m)`` tensor per map;
    returns the ``B`` kernels stacked. The kernel is linear in ``fts_out``, so with ``TIED_BATCHED`` the
    expansion runs once under ``torch.func.vmap`` over the ``B`` vectors (any expansion path is vectorised);
    if vmap cannot handle an operation, the vectors are evaluated one by one."""
    if TIED_BATCHED:
        def one(*vecs):
            with _injected(maps, vecs):
                return expand()
        try:
            return torch.func.vmap(one)(*[b.to(im.fts_out.dtype) for im, b in zip(maps, batch)])
        except Exception as e:  # noqa: BLE001 -- an unsupported op inside the expansion
            if not getattr(_evaluate_many, "_warned", False):
                warnings.warn(f"tied_breaking: vmap over the expansion failed ({type(e).__name__}: {e}); "
                              "evaluating the coefficient vectors one by one")
                _evaluate_many._warned = True
    return torch.stack([_evaluate(expand, maps, [b[i] for b in batch]) for i in range(batch[0].shape[0])])


def _parts(module, expand):
    """``(K, K_0, maps)``: the kernel and its equivariant part (the trivial coefficients only)."""
    maps = _maps(module)
    K = expand()                                                    # refreshes fts_out if needed
    trivial = [(im.fts_out * _trivial_mask(im, im.fts_out)).detach() for im in maps]
    return K, _evaluate(expand, maps, trivial), maps


def tied(module: torch.nn.Module, expand: Callable[[], torch.Tensor]) -> torch.Tensor:
    """``expand()`` (a learnable layer's kernel), tied when ``TIED_BREAKING`` is set; unchanged otherwise or
    for layers without a likelihood.

    One batched expansion (:func:`_evaluate_many`) over ``2 + P`` coefficient vectors: the trivial part of
    ``fts_out`` (gives ``K_0``), its non-trivial part (gives the breaking ``A_w lambda_perp`` directly, with the
    gradient to the likelihood) and the ``P`` probes (give ``n(w)``). The breaking is computed directly rather
    than as ``K - K_0``: for a layer whose breaking map is tiny, ``n(w)`` is tiny too and dividing the rounding
    difference ``K - K_0`` by it would turn float noise into a large spurious breaking; ``A_w lambda_perp`` and
    ``n(w)`` are both linear in ``A_w``, so their ratio is well defined (and exactly zero at uniform lambda)."""
    alpha = TIED_BREAKING
    if alpha is None or not _maps(module):
        return expand()
    maps = _maps(module)
    if not getattr(module, "_tied_warm", False):
        # the first expansion of a layer builds its lazy state (fused maps, caches; random probing inside),
        # which must not happen under vmap
        with torch.no_grad():
            expand()
        module._tied_warm = True
    for im in maps:
        im.get_fourier_transforms([])                               # refresh fts_out (with autograd) if stale
    probes = _probes(module, maps, TIED_PROBES)
    batch = []
    for i, im in enumerate(maps):
        f, mask = im.fts_out, _trivial_mask(im, im.fts_out)
        batch.append(torch.stack([(f * mask).detach(), f * (1 - mask)] + [z[i].to(f) for z in probes]))
    Ks = _evaluate_many(expand, maps, batch)                        # (2 + P, *kernel)
    K0, breaking, KP = Ks[0].float(), Ks[1].float(), Ks[2:].float()
    n2 = KP.square().flatten(1).sum(1).mean()
    # eps-smoothed norms: a kernel that is exactly zero (e.g. a zero-initialised position kernel) would
    # otherwise give a 0/0 gradient (NaN) through ||K_0|| and n(w)
    out = K0 + alpha * (K0.square().sum() + _EPS).sqrt() * breaking / (n2 + _EPS).sqrt()
    return out.to(Ks.dtype)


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
