r"""Direct-sum-level fusion of the coeff-level learnable basis.

When the basis-level map of ``escnn2/fused_basis.py`` is over its memory budget
(the wide 3D layers), a layer falls back to sampling its basis through escnn's
``SteerableKernelBasis``: a direct sum over pairs of input/output irreps, each a
``Learnable[Restricted]WignerEckartBasis`` with its own coeff-level constant map
(``_CoeffFusionMixin``). Even with that map fused, every distinct irrep pair still
costs its own GEMV against the map, plus per harmonic a GEMM with the sampled
harmonics, a reshape, a pad and a concatenation -- forward and backward. For a 3D
layer that is ~700 kernel launches and ~15 ms of CPU time per training step for
~2 ms of GPU work.

All of it is linear in the shared likelihood coefficients ``fts_out`` and every
other ingredient is constant, so this module re-expresses the whole direct sum as

    c   = W @ fts_out                       one GEMV: every coefficient block
    P_j = Ys_j @ c[rows_j].T                one GEMM per harmonic j: every block x harmonics
    S_j = zeros.index_copy(dst_j, P_j[:, src_j])   blocks into the (b, o, i) layout
    out = cat_j changeofbasis(S_j)

where ``W`` is the irrep pairs' own coeff maps, concatenated with rows ordered by
harmonic (no padding: the same few MiB the pairs already hold), and ``src_j`` /
``dst_j`` precomputed integer indices that place each product element at its basis
row and ``(o, i)`` position; positions no irrep pair occupies stay zero. The
destinations are unique, so the backward is a gather plus a scatter that only
collides where an irrep pair repeats.

Nothing is re-derived: ``W`` *is* the pairs' measured maps and ``src_j``/``dst_j`` encode the
layout escnn's ``_slices`` and the pairs' ``sample_harmonics`` define. At build time
the result is compared against the out-of-place reference assembly
(``basissampler_singleblock._sample_kernel_basis``) and the fusion declines -- with
a warning -- if they disagree.
"""

import warnings
from typing import Dict, Tuple

import numpy as np
import torch

__all__ = ["FusedDirectSum", "build_fused_direct_sum"]


class FusedDirectSum:
    """``basis.sample(points)`` for a learnable direct-sum basis, as a few large ops."""

    def __init__(self, W, harmonics, plans, out_shape, A_inv, B, points):
        self.W = W                  # (R, F) all distinct pairs' coeff rows, grouped by harmonic
        self.harmonics = harmonics  # {j: (q*i, o) harmonics, flattened}
        self.plans = plans          # [(j, row_lo, row_hi, o, q, i, K, (src, dst), B_j)]
        self.out_shape = out_shape  # (O, I)
        self.A_inv, self.B = A_inv, B
        self.points = points

    @property
    def nbytes(self):
        n = self.W.numel() * self.W.element_size()
        n += sum(t.numel() * t.element_size() for p in self.plans for t in p[7])
        n += sum(h.numel() * h.element_size() for h in self.harmonics.values())
        return n

    def valid_for(self, points):
        return points is self.points

    def __call__(self, fts_out: torch.Tensor) -> torch.Tensor:
        O, I = self.out_shape
        # Likelihood path: fp32 even under autocast (benchmarks/README.md, "Precision").
        with torch.autocast(device_type=fts_out.device.type, enabled=False):
            c = self.W @ fts_out.reshape(-1).to(self.W.dtype)
            parts = []
            for j, lo, hi, o, q, i, K, (src, dst), B_j in self.plans:
                C = c[lo:hi].view(K, o)
                prod = (self.harmonics[j] @ C.t()).view(q, i * K)
                # Gather the occupied positions and write them into zeros. (Gathering
                # from a padded zero column instead makes the backward an index_add
                # with every empty position hitting that one column: atomics
                # contending on a single address, ~3 ms per layer.)
                vals = prod.index_select(1, src)
                s = vals.new_zeros(q, B_j * O * I).index_copy(1, dst, vals).view(q, B_j, O, I)
                if self.A_inv is not None and self.B is not None:
                    s = torch.einsum("no,pboi,ij->pbnj", self.B.to(s), s, self.A_inv.to(s))
                elif self.A_inv is not None:
                    s = torch.einsum("pboi,ij->pboj", s, self.A_inv.to(s))
                elif self.B is not None:
                    s = torch.einsum("no,pboi->pbni", self.B.to(s), s)
                parts.append(s)
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)


def _distinct_pairs(basis):
    subs = {}
    for ii in range(len(basis.in_sizes)):
        for oo in range(len(basis.out_sizes)):
            sub = basis.bases[ii][oo]
            if sub is not None:
                subs.setdefault(id(sub), sub)
    return list(subs.values())


def build_fused_direct_sum(basis, points: torch.Tensor, harmonics: Dict[Tuple, torch.Tensor],
                           reference_fn, irrepmap):
    """Build a :class:`FusedDirectSum` for ``basis`` on ``points``, or return None.

    Args:
        basis: an ``escnn.kernels.SteerableKernelBasis`` whose irrep-pair bases use
               ``_CoeffFusionMixin`` and share ``irrepmap``.
        points: the sampling grid.
        harmonics: ``basis.compute_harmonics(points)``.
        reference_fn: ``() -> tensor``, the reference sampling of the same basis
                      (used once to validate the fusion).
        irrepmap: the shared ``IrrepsMapFourierBLact``.
    """
    # Build and validate in full precision whatever the caller's autocast state.
    with torch.autocast(device_type=points.device.type, enabled=False):
        return _build(basis, points, harmonics, reference_fn, irrepmap)


def _build(basis, points, harmonics, reference_fn, irrepmap):
    from .kernels.wignereckart_solver import _CoeffFusionMixin
    from .kernels.irreps_mapping import set_grad_flag

    subs = _distinct_pairs(basis)
    if not subs or not all(isinstance(s, _CoeffFusionMixin) for s in subs):
        return None
    if not all(getattr(s, "_irrepmap", None) is irrepmap for s in subs):
        return None

    device = points.device
    for s in subs:
        s._ensure_coeff_fusion(device)
    F = irrepmap.fts_out.numel()
    if not all(s._coeff_map.shape[1] == F for s in subs):
        return None

    O, I = basis.shape
    rows, plans, row_pos = [], [], 0
    harm_flat = {}
    for j in basis.js:
        dim_j = basis.dim_harmonic(j)
        if dim_j == 0:
            continue
        Ys = harmonics[j]
        q, i, o = Ys.shape
        harm_flat[j] = Ys.reshape(q * i, o).to(torch.float32)

        # rows of every distinct pair for this harmonic, and each pair's column offset
        k_off, K = {}, 0
        lo_j = row_pos
        for s in subs:
            if j not in s.js:
                continue
            g_lo, g_hi = s._coeff_groups[s.js.index(j)]
            if g_hi == g_lo:
                continue
            m, n = s.out_irrep.size, s.in_irrep.size
            n_rows = g_hi - g_lo
            if n_rows % (m * n * o):
                return None
            rows.append(s._coeff_map[g_lo:g_hi])
            k_off[id(s)] = (K, n_rows // (m * n * o), m, n)   # offset in units of o-rows
            K += n_rows // o
            row_pos += n_rows
        if K == 0:
            return None

        # placement index: output element (b, O, I) -> flat position in (i, K) or the zero
        zero = i * K
        idx = np.full((dim_j, O, I), zero, dtype=np.int64)
        for (ii, oo), sl in basis._slices.items():
            if j not in sl:
                continue
            o_s, o_e, i_s, i_e, b_s, b_e = sl[j]
            if b_e == b_s:
                continue
            sub = basis.bases[ii][oo]
            if id(sub) not in k_off:
                return None
            koff, L, m, n = k_off[id(sub)]
            if (b_e - b_s) != L * i or (o_e - o_s) != m or (i_e - i_s) != n:
                return None
            rel = np.arange(b_e - b_s)
            l, r = rel // i, rel % i                                  # b = l*i + r ("qlimn")
            mm, nn = np.meshgrid(np.arange(m), np.arange(n), indexing="ij")
            k = koff + l[:, None, None] * (m * n) + mm[None] * n + nn[None]
            idx[b_s:b_e, o_s:o_e, i_s:i_e] = r[:, None, None] * K + k
        flat = idx.reshape(-1)
        dst = np.flatnonzero(flat != zero)
        plans.append((j, lo_j, row_pos, o, q, i, K,
                      (torch.from_numpy(flat[dst]).to(device), torch.from_numpy(dst).to(device)),
                      dim_j))

    if not plans:
        return None
    W = torch.cat(rows, dim=0).to(torch.float32)
    A_inv = basis.A_inv.to(device) if basis.A_inv is not None else None
    B = basis.B.to(device) if basis.B is not None else None
    fused = FusedDirectSum(W, harm_flat, plans, (O, I), A_inv, B, points)

    # Validate against the reference assembly with a random coefficient vector (not
    # the current one: at a uniform initialisation most entries are zero, which
    # would hide a misplaced block).
    from .fused_basis import _inject_fts_out
    if not hasattr(irrepmap, "fts_out"):
        irrepmap.get_fourier_transforms([])
    gen = torch.Generator(device="cpu").manual_seed(0)
    v = torch.randn(F, generator=gen).to(device=device, dtype=irrepmap.fts_out.dtype)
    # Compare in true fp32: with TF32 matmuls (torch.set_float32_matmul_precision
    # ("high")) two differently-shaped but equivalent contractions differ by ~1e-3.
    tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.no_grad(), _inject_fts_out(irrepmap, v):
            ref = reference_fn()
            got = fused(v)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
    # Make the next real forward rebuild fts_out with autograd attached.
    set_grad_flag.recompute_ft[irrepmap] = True
    scale = ref.abs().max().item()
    err = (got.to(ref.dtype) - ref).abs().max().item() / max(scale, 1e-12)
    if got.shape != ref.shape or err > 1e-5:
        warnings.warn(f"escnn2: direct-sum fusion disagrees with the reference "
                      f"(rel err {err:.1e}); falling back to the unfused path.")
        return None
    return fused
