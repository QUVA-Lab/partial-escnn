r"""Constant-linear-map fusion for the learnable steerable basis.

Motivation
----------
With a learnable degree of equivariance the steerable basis has to be rebuilt
after every parameter update, and the textbook implementation rebuilds it out of
hundreds of tiny per-irrep-pair tensors (2x2, 4x2x2, 1x1x1 ...). On a GPU that is
pathological: for the ``o2_profile`` layer one iteration issues ~2700 CUDA ops and
~980 kernel launches to produce 836 floating-point numbers, so essentially all of
the wall clock is dispatch and launch latency rather than arithmetic.

The fix exploits the structure of the method rather than micro-tuning the kernels.
Write :math:`\hat\lambda` for the *normalised* Fourier coefficients of the learnt
likelihood (``IrrepsMapFourierBLact.fts_out``). Everything downstream of it --

  * the irrep-to-irrep maps :math:`c^{jj'}` (endomorphism contraction, block
    diagonal placement, change of basis),
  * the Clebsch-Gordan contraction and, in the restricted case, the
    irrep-restriction coefficients,
  * the contraction with the sampled steerable harmonics,
  * the basis normalisation and masking,

-- is **linear and homogeneous in** :math:`\hat\lambda`, and every other tensor
involved is a constant fixed at construction time. The sampling points are fixed
too (they are the convolution's kernel grid). Hence the whole map is

.. math::   \mathrm{basis} = T \, \hat\lambda

for a constant matrix :math:`T`, and one iteration collapses from thousands of
tiny kernels to a single GEMM. :math:`\hat\lambda` is small (18 entries for
:math:`O(2)`, 35 for :math:`SO(3)` at ``L=2``), so :math:`T` is cheap to store.

``T`` is *measured* rather than re-derived: we run the original sampling code once
per basis vector :math:`e_f` of :math:`\hat\lambda` and stack the results. The
fused path is therefore numerically identical to the original one by construction
(up to floating-point summation order), and no index algebra is duplicated here.
"""

from contextlib import ExitStack, contextmanager
from typing import List

import torch

from .kernels.irreps_mapping import IrrepsMapFourierBLact, set_grad_flag

__all__ = ["FusedLinearBasis", "build_fused_basis", "collect_irrepmaps"]


# Default cap on the size of T. The fused map costs
# (n_points * out_size * in_size * n_basis) * F floats; beyond this we leave the
# original path in place rather than silently eating GPU memory.
DEFAULT_BUDGET_BYTES = 512 * 1024 * 1024


def collect_irrepmaps(module: torch.nn.Module) -> List[IrrepsMapFourierBLact]:
    """Distinct IrrepsMapFourierBLact instances reachable from `module`.

    One instance is typically shared by every irrep-pair block of a layer (that is
    what ``layer_id`` sharing means), so deduplicate by identity and keep a stable
    order so the concatenated coefficient vector is well defined.
    """
    seen, out = set(), []
    for m in module.modules():
        if isinstance(m, IrrepsMapFourierBLact) and id(m) not in seen:
            seen.add(id(m))
            out.append(m)
    return out


def _materialise_fts_out(irrepmap: IrrepsMapFourierBLact) -> torch.Tensor:
    """Ensure ``fts_out`` exists (it is created lazily on first use)."""
    if not hasattr(irrepmap, "fts_out"):
        irrepmap.get_fourier_transforms([])
    return irrepmap.fts_out


@contextmanager
def _inject_fts_out(irrepmap: IrrepsMapFourierBLact, vec: torch.Tensor):
    """Temporarily force ``irrepmap``'s normalised coefficients to `vec`.

    Reaches into the caching protocol of IrrepsMapFourierBLact: we clear the
    per-irrep-pair caches and clear the dirty flag, so ``get_fourier_transforms``
    serves the injected vector instead of recomputing the softmax from ``fts_in``.
    """
    buffers = irrepmap._buffers
    had = "fts_out" in buffers
    old_vec = buffers.get("fts_out", None)
    old_c, old_psi = irrepmap.c, irrepmap.psi_fts
    old_flag = set_grad_flag.recompute_ft.get(irrepmap, True)
    old_dev = irrepmap._dev
    try:
        buffers["fts_out"] = vec
        irrepmap.c, irrepmap.psi_fts = {}, {}
        set_grad_flag.recompute_ft[irrepmap] = False
        irrepmap._dev = irrepmap.fts_in.device
        yield
    finally:
        if had:
            buffers["fts_out"] = old_vec
        else:
            buffers.pop("fts_out", None)
        irrepmap.c, irrepmap.psi_fts = old_c, old_psi
        set_grad_flag.recompute_ft[irrepmap] = old_flag
        irrepmap._dev = old_dev


class FusedLinearBasis:
    """Holds the constant matrix T with ``basis.flatten() == T @ concat(fts_out)``."""

    def __init__(self, T, out_shape, sizes, out_dtype, points):
        self.T = T                      # (numel(basis), F)
        self.out_shape = tuple(out_shape)
        self.sizes = list(sizes)        # per-irrepmap length of fts_out
        self.out_dtype = out_dtype
        # Kept only for identity comparison: the caller must not reuse a fused map
        # with a different sampling grid.
        self.points = points

    @property
    def nbytes(self):
        return self.T.numel() * self.T.element_size()

    def valid_for(self, points):
        return points is self.points

    def to(self, device=None, dtype=None):
        self.T = self.T.to(device=device, dtype=dtype)
        return self

    def __call__(self, fts_outs: List[torch.Tensor]) -> torch.Tensor:
        vec = fts_outs[0] if len(fts_outs) == 1 else torch.cat([v.reshape(-1) for v in fts_outs])
        T = self.T
        if T.device != vec.device:
            self.T = T = T.to(vec.device)
        # Do the contraction in T's dtype (float32) even under autocast: this is a
        # tiny GEMM on the critical numerical path, there is nothing to gain from
        # running it in half precision, and the original path produced float32.
        with torch.autocast(device_type=vec.device.type, enabled=False):
            flat = T @ vec.reshape(-1).to(T.dtype)
        return flat.view(self.out_shape).to(self.out_dtype)


def build_fused_basis(
    sample_fn,
    irrepmaps: List[IrrepsMapFourierBLact],
    points: torch.Tensor,
    budget_bytes: int = DEFAULT_BUDGET_BYTES,
):
    """Measure the constant map T by probing `sample_fn` with unit coefficient vectors.

    Args:
        sample_fn: callable taking no arguments and returning the sampled basis
                   tensor, reading the coefficients from `irrepmaps`.
        irrepmaps: the maps whose ``fts_out`` the result depends on, in a fixed order.
        points: the sampling grid the map is specialised to (stored for validation).
        budget_bytes: give up and return None if T would exceed this.

    Returns:
        FusedLinearBasis, or None if fusion is not applicable / too large.
    """
    if not irrepmaps:
        return None
    # Measure T in full precision, whatever the caller's autocast state.
    with torch.autocast(device_type=points.device.type, enabled=False):
        return _build_fused_basis(sample_fn, irrepmaps, points, budget_bytes)


def _build_fused_basis(sample_fn, irrepmaps, points, budget_bytes):
    fts = [_materialise_fts_out(im) for im in irrepmaps]
    sizes = [t.numel() for t in fts]
    F = sum(sizes)
    if F == 0:
        return None

    device = fts[0].device
    dtype = torch.float32

    with torch.no_grad():
        probe = sample_fn()
    out_shape, out_dtype = probe.shape, probe.dtype
    n_out = probe.numel()

    need = n_out * F * torch.tensor([], dtype=dtype).element_size()
    if need > budget_bytes:
        return None

    columns = torch.empty((n_out, F), device=device, dtype=dtype)
    with torch.no_grad():
        for f in range(F):
            # e_f split across the individual irrepmaps
            vecs, off = [], 0
            for size in sizes:
                v = torch.zeros(size, device=device, dtype=dtype)
                if off <= f < off + size:
                    v[f - off] = 1.0
                vecs.append(v)
                off += size
            with ExitStack() as stack:
                for im, v in zip(irrepmaps, vecs):
                    stack.enter_context(_inject_fts_out(im, v))
                columns[:, f] = sample_fn().reshape(-1).to(dtype)

    # Probing ran under no_grad and may have left `fts_out` cached without a
    # grad_fn while clearing the dirty flag. Force a recompute so the next real
    # forward pass rebuilds it with autograd attached, instead of silently
    # dropping the gradient to `fts_in`.
    for im in irrepmaps:
        set_grad_flag.recompute_ft[im] = True

    return FusedLinearBasis(columns, out_shape, sizes, out_dtype, points)
