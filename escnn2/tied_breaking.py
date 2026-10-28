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

Gram implementation (``TIED_METHOD = "gram"``, the default where the layer provides its blocks): the kernel is
linear and homogeneous in ``fts_out``, so the tied kernel is the layer's ordinary expansion at rescaled
coefficients,

.. math::  K = K(\hat\lambda_{triv} + s\,\hat\lambda_\perp), \qquad s = \alpha \|K_0\| / n(w),

one expansion. :math:`\|K_0\|^2` and :math:`n(w)^2` are quadratic forms in the weights with matrices that are
constant after construction: the kernel's irrep-pair blocks are disjoint and the fields of one pair share a
basis, so per block of ``BlocksBasisSampler`` (``k`` basis elements) :math:`\|K_0\|^2 = \sum_{t,t'}
\hat\lambda_t \hat\lambda_{t'} \sum_n c_n^T G^0_{tt'} c_n` (``t`` the trivial coefficients) and
:math:`n(w)^2 = \sum_n c_n^T G^\perp c_n / F_\perp` with :math:`G^\perp = \sum_{f \perp} B_f^T B_f`, ``B_f``
the block's basis at the unit coefficient vector ``e_f`` and ``c_n`` the weights of one field pair. The
Gram matrices (``k x k`` per block) are measured once from the layer's own sampling (chunked, vmapped over the
unit vectors) and cached on the module. :math:`n(w)` is then exact: the expectation of the probe estimate.
Layers without block structure (the hooks pass no ``gram``) use the probes.

Both implementations evaluate the layer's own expansion with injected coefficient vectors
(``fused_basis._inject_fts_out``, as the fused maps are measured), so they work for every expansion path
(basis-level, coefficient-level and direct-sum fusion, and the unfused one).

Probe implementation (``TIED_METHOD = "probes"``, the original; reproduces runs from before 2026-10-28, where
the 4-probe estimate of ``n(w)`` was up to ~21 % low): one expansion vectorised with
``torch.func.vmap`` over ``2 + P`` coefficient vectors -- the trivial part of ``fts_out`` (``K_0``), its
non-trivial part (the breaking ``A_w lambda_perp``, computed directly) and the probes (``TIED_BATCHED``;
falls back to separate expansions if vmap fails).

Hooked into ``_RdConv.expand_parameters`` (R2Conv, R3Conv and the grid attention layers),
``Linear.expand_parameters``, the point convolutions' ``expand_probe_filter`` (and its eval cache) and
``DepthwisePointKernel.filters``, all with a :class:`GramSpec`. Not into the implicit kernels.

:func:`breaking_fraction` measures :math:`\|K - K_0\| / \|K\|` for any learnable layer, tied or not.
"""

import warnings
from contextlib import ExitStack, contextmanager
from typing import Callable, List, Optional

import torch

from .fused_basis import _inject_fts_out, _materialise_fts_out, collect_irrepmaps
from .kernels.irreps_mapping import _NO_REFRESH

__all__ = ["TIED_BREAKING", "TIED_METHOD", "GramSpec", "TIED_PROBES", "TIED_BATCHED", "tied", "breaking_fraction"]

# None: off (the original layers). A float alpha: tie the breaking to alpha ||K_0||.
TIED_BREAKING: Optional[float] = None
# "gram": one expansion at rescaled coefficients, norms from constant Gram matrices (layers that pass ``gram``);
# "probes": 2 + P expansions (the original implementation; always used for layers without ``gram``).
TIED_METHOD: str = "gram"
# Memory budget (bytes) for the basis samples of one vmapped chunk of unit vectors when measuring the Gram
# matrices (a block's basis at one unit vector can be > 1 GB in wide 3D layers).
GRAM_CHUNK_BYTES: int = 256 * 2**20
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


class GramSpec:
    """What :func:`tied` needs for the Gram implementation: the layer's ``BlocksBasisSampler``, how a block's
    basis is sampled (``block_basis(block_sampler) -> (p, o, i, k)``, as the expansion samples it) and the
    weights (``(dim,)`` or ``(n, dim)`` for several kernels sharing the sampler)."""

    def __init__(self, sampler, block_basis: Callable, weights: torch.Tensor):
        self.sampler, self.block_basis, self.weights = sampler, block_basis, weights


def _grams(module, maps, spec: GramSpec, key):
    """Per block ``io_pair -> (G0 (T, T, k, k), Gperp (k, k))`` and ``F_perp``, measured once and cached."""
    cache = getattr(module, "_tied_grams", None)
    if cache is not None and cache[0] == key:
        return cache[1]
    fs = [_materialise_fts_out(im).detach() for im in maps]
    masks = [_trivial_mask(im, f) for im, f in zip(maps, fs)]
    sizes = [f.numel() for f in fs]
    offsets = [sum(sizes[:i]) for i in range(len(sizes))]
    F = sum(sizes)
    triv = [o + int(i) for o, m in zip(offsets, masks) for i in torch.nonzero(m).flatten()]
    perp = [f for f in range(F) if f not in set(triv)]

    def unit_batch(idx):
        """One (len(idx), F_m) tensor per map: the unit vectors e_f, f in idx."""
        out = []
        for f, o, n in zip(fs, offsets, sizes):
            b = torch.zeros(len(idx), n, device=f.device, dtype=f.dtype)
            for r, j in enumerate(idx):
                if o <= j < o + n:
                    b[r, j - o] = 1.0
            out.append(b)
        return out

    grams = {}
    sampler = spec.sampler
    with torch.no_grad():
        for io_pair in sampler._representations_pairs:
            block = getattr(sampler, f"block_sampler_{io_pair}")
            sample = lambda block=block: spec.block_basis(block)
            k = block.dimension()
            Bt = _evaluate_many(sample, maps, unit_batch(triv)).float().reshape(len(triv), -1, k)
            G0 = torch.einsum("tpk,spl->tskl", Bt, Bt)
            Gp = torch.zeros(k, k, dtype=torch.float32, device=Bt.device)
            chunk = max(1, GRAM_CHUNK_BYTES // max(1, Bt[0].numel() * 4))
            for c in range(0, len(perp), chunk):
                Bs = _evaluate_many(sample, maps, unit_batch(perp[c:c + chunk])).float().reshape(-1, Bt.shape[1], k)
                for B in Bs:
                    # a unit vector only reaches the basis elements whose tensor product contains its irrep (none
                    # beyond the bandlimit): accumulate the Gram matrix of the non-zero columns only
                    nz = torch.nonzero(B.abs().amax(0) > 0).flatten()
                    if nz.numel():
                        Bn = B[:, nz]
                        Gp[nz[:, None], nz[None, :]] += Bn.T @ Bn
                del Bs
            grams[io_pair] = (G0, Gp)
    # group the blocks by basis size k: one gathered einsum per group per step instead of two per block (layers
    # with many irrep types have tens of small blocks, and per-block ops are launch-bound)
    T = len(triv)
    R = spec.weights.numel() // sampler.dimension()          # kernels sharing the sampler (depthwise: fields)
    dim = sampler.dimension()
    by_k = {}
    for io_pair, (G0, Gp) in grams.items():
        by_k.setdefault(Gp.shape[0], []).append(io_pair)
    groups = []
    for k, pairs in by_k.items():
        rows = []
        for io_pair in pairs:
            lo, hi = sampler._weights_ranges[io_pair]
            pos = torch.arange(lo, hi).reshape(-1, k)                                      # (n_b, k)
            rows.append(torch.cat([pos + r * dim for r in range(R)]))                     # (R n_b, k)
        n_max = max(r.shape[0] for r in rows)
        # padding points at the extra zero appended to the flattened weights
        idx = torch.full((len(pairs), n_max, k), R * dim, dtype=torch.long)
        for b, r in enumerate(rows):
            idx[b, :r.shape[0]] = r
        G = torch.stack([torch.cat([grams[p][1][None], grams[p][0].reshape(T * T, k, k)]) for p in pairs])
        groups.append((idx.to(G.device), G))                                               # G: (B, 1 + T^2, k, k)
    out = (groups, len(perp), T)
    module._tied_grams = (key, out)
    return out


def _tied_gram(module, expand, spec: GramSpec, alpha: float, maps) -> torch.Tensor:
    weights = spec.weights
    key = (str(weights.device), id(spec.sampler))
    groups, F_perp, T = _grams(module, maps, spec, key)
    for im in maps:
        im.get_fourier_transforms([])                               # refresh fts_out (with autograd) if stale
    fs = [im.fts_out for im in maps]
    cache = getattr(module, "_tied_masks", None)
    if cache is None or cache[0] != key:
        # cached device tensors: no per-step mask building, host copies or boolean indexing (a device sync)
        masks = [_trivial_mask(im, f.detach()) for im, f in zip(maps, fs)]
        cache = (key, masks, [torch.nonzero(m).flatten() for m in masks])
        module._tied_masks = cache
    _, masks, triv_idx = cache
    v = torch.cat([f.detach()[i] for f, i in zip(fs, triv_idx)]).float()              # trivial coefficients
    flat = torch.cat([weights.reshape(-1).float(), weights.new_zeros(1, dtype=torch.float32)])
    q = 0
    for idx, G in groups:
        c = flat[idx]                                                                       # (B, n, k)
        q = q + torch.einsum("bgkl,bnl->bgnk", G, c).mul(c[:, None]).sum((0, 2, 3))       # (1 + T^2,)
    qp, q0 = q[0], (q[1:].reshape(T, T) * v[:, None] * v[None, :]).sum()
    s = alpha * (q0.clamp_min(0) + _EPS).sqrt() / (qp.clamp_min(0) / max(F_perp, 1) + _EPS).sqrt()
    vecs = [((f * m).detach() + s.to(f.dtype) * (f * (1 - m.to(f.dtype)))) for f, m in zip(fs, masks)]
    with _injected(maps, vecs):
        return expand()


def tied(module: torch.nn.Module, expand: Callable[[], torch.Tensor], gram: Optional[GramSpec] = None) -> torch.Tensor:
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
    if gram is not None and TIED_METHOD == "gram":
        return _tied_gram(module, expand, gram, alpha, maps)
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
def breaking_fraction(module: torch.nn.Module, expand: Callable[[], torch.Tensor],
                      gram: Optional[GramSpec] = None) -> float:
    """``||K - K_0|| / ||K||`` of the kernel ``expand()`` returns (tied or not)."""
    if not _maps(module):
        return 0.0
    if TIED_BREAKING is None:
        K, K0, _ = _parts(module, expand)
        return float((K - K0).norm() / K.norm().clamp_min(1e-12))
    # tied: K = K0 + breaking, K0 the untied equivariant part
    _, K0, _ = _parts(module, expand)
    K = tied(module, expand, gram)
    return float((K - K0).norm() / K.norm().clamp_min(1e-12))
