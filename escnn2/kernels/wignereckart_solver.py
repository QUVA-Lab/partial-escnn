import numpy as np

from escnn.kernels.steerable_basis import IrrepBasis
from escnn.kernels.steerable_filters_basis import SteerableFiltersBasis

from .irreps_mapping import (
    IrrepsMap,
    IrrepsMapFourier,
    IrrepsMapFourierBL,
    IrrepsMapFourierBLact,
    set_grad_flag,
    _RECOMPUTE_FT,
)
from ..fused_basis import _inject_fts_out
from .. import basissampler_singleblock as _sbs  # OUT_OF_PLACE_ASSEMBLY switch

from escnn.group import *

import torch

from typing import TYPE_CHECKING, Optional, Union, Tuple, Dict, Iterable, List
from collections import defaultdict
from itertools import chain

from torch.backends import opt_einsum
import time

import opt_einsum as ein

__all__ = [
    "WignerEckartBasis",
    "RestrictedWignerEckartBasis",
    "LearnableWignerEckartBasis",
    "LearnableRestictedWignerEckartBasis",
]

torch._dynamo.config.cache_size_limit = 200

# Serve the coefficient blocks from one precomputed constant map (see
# _CoeffFusionMixin) instead of rebuilding them per irrep pair. Set to False to get
# the original per-block reconstruction, for A-B measurement and as the reference in
# the numerical-equivalence tests.
FUSE_COEFF = True


class _CoeffFusionMixin:
    r"""Replaces per-irrep-pair coefficient reconstruction with one constant GEMM.

    The coefficient blocks are linear and homogeneous in the irrep mapping's
    normalised Fourier coefficients :math:`\hat\lambda` (``fts_out``), and every other
    tensor in their construction -- Clebsch-Gordan coefficients, change of basis,
    endomorphism bases, irrep-restriction coefficients -- is fixed at construction
    time. So the whole collection of blocks is one constant matrix times
    :math:`\hat\lambda`, which we measure once by probing the reference
    implementation with unit vectors.

    This is the memory-cheap counterpart of the basis-level fusion in
    ``escnn2/fused_basis.py``: it keeps the (few) contractions against the sampled
    harmonics, but its constant matrix is roughly ``n_points * multiplicity / dim(j)``
    times smaller, which is what makes it usable for the wide 3D layers where the
    basis-level map does not fit in the memory budget.

    Subclasses provide ``_coeff_reference`` and ``_coeff_is_empty``.

    The block layout is grouped by basis harmonic, so ``sample_harmonics`` can take a
    single contiguous *view* per harmonic instead of concatenating blocks -- that
    alone removes the per-block device-to-device copies.
    """

    if TYPE_CHECKING:
        # Provided by the host class (an IrrepBasis subclass); declared here only so
        # that static type checkers can follow the mixin's use of them.
        js: List[Tuple]
        shape: Tuple[int, int]
        in_irrep: IrreducibleRepresentation
        out_irrep: IrreducibleRepresentation
        _irrepmap: IrrepsMapFourierBLact

        def dim_harmonic(self, j: Tuple) -> int: ...

        def register_buffer(self, name: str, tensor: Optional[torch.Tensor],
                            persistent: bool = True) -> None: ...

    # Constant map and its layout, set by _build_coeff_fusion (None until built).
    _coeff_map: Optional[torch.Tensor]
    _coeff_shapes: Dict[Tuple[int, int], Tuple[int, int, Tuple[int, ...]]]
    _coeff_groups: Dict[int, Tuple[int, int]]

    def _coeff_reference(self, idx_basis: int, idx_cg_j: int) -> torch.Tensor:
        raise NotImplementedError

    def _coeff_is_empty(self, idx_basis: int, idx_cg_j: int) -> bool:
        raise NotImplementedError

    def _n_cg(self) -> int:
        raise NotImplementedError

    def _build_coeff_fusion(self, device):
        """Measure the constant map; populates ``_coeff_map`` and the index tables."""
        # Full precision whatever the caller's autocast state: this map is constant
        # for the rest of training.
        with torch.autocast(device_type=torch.device(device).type, enabled=False):
            self._build_coeff_fusion_fp32(device)

    def _build_coeff_fusion_fp32(self, device):
        irrepmap = self._irrepmap
        if not hasattr(irrepmap, "fts_out"):
            irrepmap.get_fourier_transforms([])
        F = irrepmap.fts_out.numel()

        # Layout: blocks grouped by basis harmonic, in the order sample_harmonics
        # consumes them.
        keys, group_slices, shapes = [], {}, {}
        offset = 0
        for b_basis in range(len(self.js)):
            start = offset
            for b_cg in range(self._n_cg()):
                if self._coeff_is_empty(b_basis, b_cg):
                    continue
                with torch.no_grad():
                    shape = tuple(self._coeff_reference(b_basis, b_cg).shape)
                n = int(np.prod(shape)) if shape else 0
                if n == 0:
                    continue
                keys.append((b_basis, b_cg))
                shapes[(b_basis, b_cg)] = (offset, offset + n, shape)
                offset += n
            group_slices[b_basis] = (start, offset)

        total = offset
        M = torch.zeros((total, F), device=device, dtype=torch.float32)
        if total:
            with torch.no_grad():
                for f in range(F):
                    e = torch.zeros(F, device=device, dtype=torch.float32)
                    e[f] = 1.0
                    with _inject_fts_out(irrepmap, e):
                        for key in keys:
                            lo, hi, _ = shapes[key]
                            M[lo:hi, f] = self._coeff_reference(*key).reshape(-1)

        # Probing ran under no_grad; force the next real forward to rebuild fts_out
        # with autograd attached so the gradient to fts_in is not silently dropped.
        _RECOMPUTE_FT[irrepmap] = True

        self.register_buffer("_coeff_map", M, persistent=False)
        self._coeff_shapes = shapes
        self._coeff_groups = group_slices
        self._coeff_total = total
        self._coeff_flat_cache = None

    def _ensure_coeff_fusion(self, device) -> torch.Tensor:
        """The constant map on ``device``, built (or rebuilt) if needed."""
        M = getattr(self, "_coeff_map", None)
        if M is None or M.device != device:
            self._build_coeff_fusion(device)
            M = self._coeff_map
        assert M is not None
        return M

    def _coeff_flat(self, device) -> torch.Tensor:
        """All coefficient blocks, flattened, as one contraction against fts_out."""
        M = self._ensure_coeff_fusion(device)
        irrepmap = self._irrepmap
        irrepmap.get_fourier_transforms([])
        fts_out = irrepmap.fts_out
        cached = self._coeff_flat_cache
        # Reuse within a forward pass only when gradients are off: a cached tensor
        # carrying a grad_fn from an earlier iteration would reference a freed graph.
        if cached is not None and not torch.is_grad_enabled() and cached[0] is fts_out:
            return cached[1]
        # fp32 even under autocast, like FusedLinearBasis: this is the likelihood
        # path, which the networks are very sensitive to (benchmarks/README.md).
        with torch.autocast(device_type=fts_out.device.type, enabled=False):
            flat = M @ fts_out.reshape(-1).to(M.dtype)
        self._coeff_flat_cache = (fts_out, flat)
        return flat

    def coeff(self, idx_basis: int, idx_cg_j: int) -> torch.Tensor:
        """Coefficient block for an (basis harmonic, CG irrep) pair, as a fused view."""
        if not FUSE_COEFF:
            return self._coeff_reference(idx_basis, idx_cg_j)
        entry = getattr(self, "_coeff_shapes", None)
        if entry is None:
            self._ensure_coeff_fusion(self._irrepmap.fts_in.device)
            entry = self._coeff_shapes
        key = (idx_basis, idx_cg_j)
        if key not in entry:
            # Structurally empty block: fall back to the reference, which returns
            # the correctly-shaped zero-width tensor.
            return self._coeff_reference(idx_basis, idx_cg_j)
        lo, hi, shape = entry[key]
        M = self._coeff_map
        assert M is not None  # built together with _coeff_shapes
        return self._coeff_flat(M.device)[lo:hi].view(shape)

    def _sample_harmonics_new(self, points: Dict[Tuple, torch.Tensor]) -> Dict[Tuple, torch.Tensor]:
        """``sample_harmonics(points)`` without an ``out`` buffer: returns each
        harmonic's einsum result reshaped to the output layout, instead of
        accumulating it in place into a view of a zero tensor -- whose backward
        (``CopySlices``) clones the tensor, once per harmonic per irrep pair."""
        res = {}
        for b_basis, j_basis in enumerate(self.js):
            Ys = points[j_basis]
            dim = self.dim_harmonic(j_basis)
            group = self._coeff_group(b_basis, Ys.device) if dim else None
            if group is None:
                res[j_basis] = Ys.new_zeros((Ys.shape[0], dim, self.shape[0], self.shape[1]))
                continue
            # == einsum("lmno,qio->qlimn", coeff, Ys), written as one GEMM: einsum's
            # CPU-side planning costs ~5x the matmul at these sizes, and this runs once
            # per harmonic per distinct irrep pair, in both directions.
            q, i, o = Ys.shape
            m, n = self.out_irrep.size, self.in_irrep.size
            prod = Ys.reshape(q * i, o) @ group.view(-1, o).t()          # (q*i, l*m*n)
            res[j_basis] = (
                prod.view(q, i, -1, m, n).transpose(1, 2).reshape(q, dim, self.shape[0], self.shape[1])
            )
        return res

    def _coeff_group(self, idx_basis: int, device):
        """Contiguous view of every block for one basis harmonic, or None if empty."""
        if not FUSE_COEFF:
            # Reference behaviour: rebuild each block and concatenate them.
            parts = [
                c.reshape(-1)
                for c in (
                    self._coeff_reference(idx_basis, b)
                    for b in range(self._n_cg())
                    if not self._coeff_is_empty(idx_basis, b)
                )
                if c.numel()
            ]
            return torch.cat(parts) if parts else None
        self._ensure_coeff_fusion(device)
        lo, hi = self._coeff_groups[idx_basis]
        if hi == lo:
            return None
        return self._coeff_flat(device)[lo:hi]


def direct_sum(matrices):
    """
    Compute the direct sum of multiple matrices.

    Args:
        *matrices: Variable number of matrices (torch tensors).

    Returns:
        torch.Tensor: Resulting direct sum matrix.
    """
    # Compute the total number of rows and columns for the final block matrix
    print(matrices[0])
    total_rows = sum(m.size(0) for m in matrices)
    total_cols = sum(m.size(1) for m in matrices)

    # Initialize the result with zeros
    result = torch.zeros(
        (total_rows, total_cols), dtype=matrices[0].dtype, device=matrices[0].device
    )

    # Place each matrix along the diagonal
    current_row, current_col = 0, 0
    for m in matrices:
        rows, cols = m.size()
        result[current_row : current_row + rows, current_col : current_col + cols] = m
        current_row += rows
        current_col += cols

    return result


class LearnableWignerEckartBasis(_CoeffFusionMixin, IrrepBasis):
    def __init__(
        self,
        basis: SteerableFiltersBasis,
        in_irrep: Union[str, IrreducibleRepresentation, int],
        out_irrep: Union[str, IrreducibleRepresentation, int],
        layer_id: int = None,
        **mapping_kwargs,
    ):
        r"""
        Learnable Wigner Eckart-based basis.
        Initially, essentially solves the kernel constraint for a pair of input and output :math:`G`-irreps by using the Wigner-Eckart theorem
        described in Theorem 2.1 of
        `A Program to Build E(N)-Equivariant Steerable CNNs <https://openreview.net/forum?id=WE4qe9xlnQw>`_
        (see also
        `A Wigner-Eckart Theorem for Group Equivariant Convolution Kernels <https://arxiv.org/abs/2010.10952>`_
        ).

        However, implements it as described in <https://arxiv.org/abs/2406.03946>, parameterising the equivariance as a
        learnable likelihood distribution, allowing breaking of equivariance.

        The method relies on a :math:`G`-Steerable basis of scalar functions over the base space.

        Args:
            basis (SteerableFiltersBasis): a `G`-steerable basis for scalar functions over the base space
            in_repr (IrreducibleRepresentation): the input irrep
            out_repr (IrreducibleRepresentation): the output irrep
            layer_id (int, optional, default=None): Identifier of the layer ID. Layers with the same ID share the degree of
                                                    equivariance.
            **mapping_kwargs: Additional kwargs for the irrep mapping.

        """

        self.layer_id = layer_id
        group = basis.group

        in_irrep = group.irrep(*group.get_irrep_id(in_irrep))
        out_irrep = group.irrep(*group.get_irrep_id(out_irrep))

        assert in_irrep.group == group
        assert out_irrep.group == group
        assert in_irrep.group == out_irrep.group

        # print(in_irrep, out_irrep)

        self.m = in_irrep.id
        self.n = out_irrep.id

        self._js_cg = group._tensor_product_irreps(self.m, self.n)

        _js = basis.js

        _js = [j for j, _ in _js if basis.multiplicity(j) > 0]

        self._basis_to_cg = defaultdict(list)

        irrepmap = IrrepsMapFourierBLact._generator(
            self.layer_id, group, **mapping_kwargs
        )

        dim = 0
        self._dim_harmonics = {}
        self._jJl = {}
        with torch.no_grad():
            for j in _js:
                jJl = len(self._js_cg)
                # jJl = len(self._basis_to_cg[j])
                self._dim_harmonics[j] = (
                    basis.multiplicity(j)
                    # * jJl
                    # * 1  # group.irrep(*j).sum_of_squares_constituents
                    * sum(irrepmap.dim(j, _j) * _jJl for _j, _jJl in self._js_cg)
                )

                dim += self._dim_harmonics[j]

        for j, jJl in self._js_cg:
            self._jJl[j] = jJl

        super(LearnableWignerEckartBasis, self).__init__(
            basis, in_irrep, out_irrep, dim, harmonics=_js
        )
        # SteerableFiltersBasis: a `G`-steerable basis for scalar functions over the base space
        self.basis = basis
        self._irrepmap = irrepmap

        _cg = [
            torch.tensor(
                group._clebsh_gordan_coeff(self.n, self.m, j), dtype=torch.float32
            )
            for j, _ in self._js_cg
        ]

        self._irrepmap = irrepmap
        self._empty_c = set()
        with torch.no_grad():
            for j_basis in self.js:
                for j_cg, _ in self._js_cg:
                    c = self._irrepmap(j_basis, j_cg)
                    if not all(c.shape):
                        self._empty_c.add((j_basis, j_cg))

        for b, j in enumerate(self._js_cg):
            self.register_buffer(f"clebsch_gordan_{b}", _cg[b])

    def _coeff_reference(self, idx_basis: int, idx_cg_j: int) -> torch.Tensor:
        r"""Uses the irrepmapping to compute the coefficients for the basis using basis irrep and irrep from
         clebsch-gordan decomposition.

        This is the reference implementation. ``coeff`` (from _CoeffFusionMixin)
        serves the same values out of one precomputed constant map; this is kept as
        the definition of the computation and is what the map is measured from.

        Args:
            idx_baxis (int): index of the basis irrep.
            idx_cg_j (int): index of clebsch gordan irrep
        Returns:
            coeff (torch.Tensor): basis coefficients
        """
        clebsch = getattr(self, f"clebsch_gordan_{idx_cg_j}")
        j_basis, (j_cg, _) = self.js[idx_basis], self._js_cg[idx_cg_j]
        c = self._irrepmap(j_basis, j_cg)
        return torch.einsum("nmsi,koi->ksnmo", clebsch, c)

    def _coeff_is_empty(self, idx_basis: int, idx_cg_j: int) -> bool:
        return (self.js[idx_basis], self._js_cg[idx_cg_j][0]) in self._empty_c

    def _n_cg(self) -> int:
        return len(self._js_cg)

    def sample_harmonics(
        self, points: Dict[Tuple, torch.Tensor], out: Dict[Tuple, torch.Tensor] = None
    ) -> Dict[Tuple, torch.Tensor]:
        if out is None and _sbs.OUT_OF_PLACE_ASSEMBLY:
            return self._sample_harmonics_new(points)
        if out is None:
            out = {
                j: torch.zeros(
                    (
                        points[j].shape[0],
                        self.dim_harmonic(j),
                        self.shape[0],
                        self.shape[1],
                    ),
                    device=points[j].device,
                    dtype=points[j].dtype,
                )
                for j in self.js
            }

        for j in self.js:
            if j in out:
                assert out[j].shape == (
                    points[j].shape[0],
                    self.dim_harmonic(j),
                    self.shape[0],
                    self.shape[1],
                ), (
                    out[j].shape,
                    points[j].shape[0],
                    self.dim_harmonic(j),
                    self.shape[0],
                    self.shape[1],
                )

        for b_basis, j_basis in enumerate(self.js):
            if j_basis not in out:
                continue

            # All coefficient blocks for this basis harmonic come out of the fused
            # constant map already adjacent in memory, so this is a view rather than
            # a concatenation of N_cg separately-computed tensors, and feeds a single
            # einsum. Kernel launches drop from O(N_js * N_cg) to O(N_js).
            Ys = points[j_basis]
            group = self._coeff_group(b_basis, Ys.device)
            if group is None:
                continue
            coeff_all = group.view(-1, self.out_irrep.size, self.in_irrep.size, Ys.shape[2])
            out[j_basis].view(
                (
                    Ys.shape[0],
                    self.dim_harmonic(j_basis) // Ys.shape[1],
                    Ys.shape[1],
                    self.out_irrep.size,
                    self.in_irrep.size,
                )
            )[:] += torch.einsum("lmno,qio->qlimn", coeff_all, Ys)

        return out

    def dim_harmonic(self, j: Tuple) -> int:
        if j in self._dim_harmonics:
            return self._dim_harmonics[j]
        else:
            return 0

    def attrs_j_iter(self, j: Tuple) -> Iterable:
        if self.dim_harmonic(j) == 0:
            return

        idx = self._start_index[j]

        j_attr = {"irrep:" + k: v for k, v in self.group.irrep(*j).attributes.items()}
        steerable_basis_j_attr = list(self.basis.steerable_attrs_j_iter(j))
        # nr_c_mats = 1  # self.group.irrep(*j).sum_of_squares_constituents
        # for k in range(nr_c_mats):
        for _j, _ in self._js_cg:
            for k in range(self._irrepmap.dim(j, _j)):
                for s in range(self._jJl[_j]):
                    for i, attr_i in enumerate(steerable_basis_j_attr):
                        attr = j_attr.copy()
                        attr.update(**attr_i)
                        attr["idx"] = idx
                        attr["j"] = j
                        attr["i"] = i
                        attr["s"] = s
                        attr["k"] = k
                        attr["_j"] = _j
                        idx += 1

                        yield attr

    def attrs_j(self, j: Tuple, idx) -> Dict:
        assert 0 <= idx < self.dim_harmonic(j)
        full_idx = self._start_index[j] + idx

        dim = self.basis.multiplicity(j)

        attr = {"irrep:" + k: v for k, v in self.group.irrep(*j).attributes.items()}

        i = idx % dim
        attr_i = self.basis.steerable_attrs_j(j, i)

        attr.update(**attr_i)
        attr["idx"] = full_idx
        attr["j"] = j
        attr["i"] = i
        attr["s"] = (idx // dim) % self._jJl[j]
        _k = idx // (dim * self._jJl[j])

        p = 0
        for _j, _ in self._js_cg:
            if _k < p + self._irrepmap.dim(j, _j):
                _k = _k - p
                break
            p += self._irrepmap.dim(j, _j)

        attr["k"] = _k
        attr["_j"] = _j

        return attr

    def __getitem__(self, idx):
        assert 0 <= idx < self.dim

        i = idx
        for j in self.js:
            dim = self.dim_harmonic(j)
            if i < dim:
                break
            else:
                i -= dim

        return self.attrs_j(j, i)

    def __iter__(self):
        for j in self.js:
            for attr in self.attrs_j_iter(j):
                yield attr
        # return chain(self.attrs_j_iter(j) for j in self.js)

    def __eq__(self, other):
        if not isinstance(other, LearnableWignerEckartBasis):
            return False
        elif (
            self.basis != other.basis
            or self.in_irrep != other.in_irrep
            or self.out_irrep != other.out_irrep
            or self.layer_id != other.layer_id
        ):
            # TODO check isomorphism too!
            return False
        elif len(self.js) != len(other.js):
            return False
        else:
            for b_basis, (j, i) in enumerate(zip(self.js, other.js)):
                for b_cg, (j_cg, i_cg) in enumerate(zip(self._js_cg, other._js_cg)):
                    if (
                        j != i
                        or j_cg != i_cg
                        or not torch.allclose(
                            self.coeff(b_basis, b_cg), other.coeff(b_basis, b_cg)
                        )
                    ):
                        return False
            return True

    def __hash__(self):
        return (
            hash(self.basis)
            + hash(self.in_irrep)
            + hash(self.out_irrep)
            + hash(tuple(self.js))
            + hash(self.layer_id)
        )

    _cached_instances = {}

    @classmethod
    def _generator(
        cls,
        basis: SteerableFiltersBasis,
        psi_in: Union[IrreducibleRepresentation, Tuple],
        psi_out: Union[IrreducibleRepresentation, Tuple],
        **kwargs,
    ) -> "IrrepBasis":
        assert len(kwargs) == 2
        assert "layer_id" in kwargs
        assert "mapping_kwargs" in kwargs
        layer_id = kwargs["layer_id"]
        mapping_kwargs = kwargs["mapping_kwargs"]

        psi_in = basis.group.irrep(*basis.group.get_irrep_id(psi_in))
        psi_out = basis.group.irrep(*basis.group.get_irrep_id(psi_out))

        key = (basis, psi_in.id, psi_out.id, layer_id)

        if key not in cls._cached_instances:
            cls._cached_instances[key] = LearnableWignerEckartBasis(
                basis,
                in_irrep=psi_in,
                out_irrep=psi_out,
                layer_id=layer_id,
                **mapping_kwargs,
            )
        return cls._cached_instances[key]


class LearnableRestrictedWignerEckartBasis(_CoeffFusionMixin, IrrepBasis):
    def __init__(
        self,
        basis: SteerableFiltersBasis,
        sg_id: Tuple,
        in_irrep: Union[str, IrreducibleRepresentation, int],
        out_irrep: Union[str, IrreducibleRepresentation, int],
        layer_id: int = None,
        **mapping_kwargs,
    ):
        r"""

        Learnable Wigner Eckart-based basis (learnable degree of equivariance).
        Initially, essentially solves the kernel constraint for a pair of input and output :math:`G`-irreps by using the Wigner-Eckart theorem
        described in Theorem 2.1 of
        `A Program to Build E(N)-Equivariant Steerable CNNs <https://openreview.net/forum?id=WE4qe9xlnQw>`_
        (see also
        `A Wigner-Eckart Theorem for Group Equivariant Convolution Kernels <https://arxiv.org/abs/2010.10952>`_
        ).

        However, implements it as described in <https://arxiv.org/abs/2406.03946>, parameterising the equivariance as a
        learnable likelihood distribution, allowing breaking of equivariance.

        This method implicitly constructs the required :math:`G`-steerable basis for scalar functions on the base space
        from a :math:`G'`-steerable basis, with :math:`G' > G` a larger group, according to Equation 5 from the same
        paper.


        The equivariance group :math:`G < G'` is identified by the input id ``sg_id``.

        .. warning::
            Note that the group :math:`G'` associated with ``basis`` is generally not the same as the group :math:`G`
            associated with ``in_irrep`` and ``out_irrep`` and which the resulting kernel basis is equivariant to.

        Args:
            basis (SteerableFiltersBasis): :math:`G'`-steerable basis for scalar filters
            sg_id (tuple): id of :math:`G` as a subgroup of :math:`G'`.
            in_repr (IrreducibleRepresentation): the input `G`-irrep
            out_repr (IrreducibleRepresentation): the output `G`-irrep
            layer_id (int, optional, default=None): Identifier of the layer ID. Layers with the same ID share the degree of
                                                    equivariance.
            **mapping_kwargs: Additional kwargs for the irrep mapping.

        """
        self.layer_id = layer_id

        # the larger group G'
        _G = basis.group

        G = _G.subgroup(sg_id)[0]
        # Group: the smaller equivariance group G
        self.group = G
        self.sg_id = sg_id

        in_irrep = G.irrep(*G.get_irrep_id(in_irrep))
        out_irrep = G.irrep(*G.get_irrep_id(out_irrep))

        assert in_irrep.group == G
        assert out_irrep.group == G
        assert in_irrep.group == out_irrep.group
        # J and l
        self.m = in_irrep.id
        self.n = out_irrep.id

        # irreps j' of G in the decomposition of the tensor product of in_irrep and out_irrep (CG^lJ)
        self._js_G = G._tensor_product_irreps(self.m, self.n)

        j_star_s = set()
        j_star_s_restriction = defaultdict(list)

        # for each harmonic jˆ* to consider
        for j_star in set(j_star for j_star, _ in basis.js):
            if basis.multiplicity(j_star) == 0:
                continue

            # restrict the corresponding G' irrep j to G
            j_G = _G.irrep(*j_star).restrict(sg_id)

            # for each G-irrep j' in the tensor product decomposition of in_irrep and out_irrep
            for _j, _ in self._js_G:
                # irrep-decomposition coefficients of j in j_star
                id_coeff_l = []
                p = 0
                # for each G-irrep j in the restriction of j_star to G
                for j in j_G.irreps:
                    size = G.irrep(*j).size
                    # if the restricted irrep contains one of the irreps in the tensor product
                    # if i == j:
                    change_of_basis = j_G.change_of_basis_inv[p : p + size, :]
                    id_coeff_l.append(change_of_basis)
                    id_coeff = change_of_basis[None, :]

                    p += size

                    # store j irrep-decomposition coefficients
                    j_star_s.add(j_star)
                    j_star_s_restriction[j_star].append((j, id_coeff))

        j_star_s = sorted(list(j_star_s))
        irrepmap = IrrepsMapFourierBLact._generator(self.layer_id, G, **mapping_kwargs)

        _cg = []
        _id_coeffs = []
        self._dim_harmonics = {}
        self._j_stars_restriction = {}
        dim = 0

        for _j_cg, _ in self._js_G:
            _cg.append(
                torch.tensor(
                    G._clebsh_gordan_coeff(self.n, self.m, _j_cg),
                    dtype=torch.float32,
                )
            )
            # print(
            #     _cg[-1].shape,
            #     out_irrep.size,
            #     in_irrep.size,
            #     G.irrep(*G.get_irrep_id(_j_cg)).size,
            # )

        for j_star in j_star_s:
            self._j_stars_restriction[j_star] = [
                (j, id_coeff.shape[0]) for j, id_coeff in j_star_s_restriction[j_star]
            ]
            # print(j_star, self._j_stars_restriction[j_star])
            with torch.no_grad():
                self._dim_harmonics[j_star] = sum(
                    irrepmap.dim(j, _j) * _jJl * t
                    for _j, _jJl in self._js_G
                    for j, t in self._j_stars_restriction[j_star]
                )
                dim += self._dim_harmonics[j_star] * basis.multiplicity(j_star)

        self._jJl = {}
        for _j, _jJl in self._js_G:
            self._jJl[_j] = _jJl

        # This sets j_star_s as self.js
        super(LearnableRestrictedWignerEckartBasis, self).__init__(
            basis, in_irrep, out_irrep, dim, harmonics=j_star_s
        )

        for j_star in self.js:
            _id_coeffs.append(
                [
                    torch.tensor(id_coeff, dtype=torch.float32)
                    for _, id_coeff in j_star_s_restriction[j_star]
                ]
            )

        self._irrepmap = irrepmap
        self._empty_c = set()
        with torch.no_grad():
            for j_star in self.js:
                for _j_cg, _ in self._js_G:
                    for j, _ in self._j_stars_restriction[j_star]:
                        with torch.no_grad():
                            c = self._irrepmap(j, _j_cg)
                            if not all(c.shape):
                                self._empty_c.add((j, _j_cg))

        # SteerableFiltersBasis: a `G'`-steerable basis for scalar functions over the base space, for the larger
        # group `G' > G`
        self.basis = basis

        for b, j_star in enumerate(self.js):
            # Setting nr_restrictions = [jjˆ*]
            setattr(self, f"nr_restrictions_{b}", len(j_star_s_restriction[j_star]))
            for _j in range(len(j_star_s_restriction[j_star])):

                self.register_buffer(f"id_coeffs_{b}_{_j}", _id_coeffs[b][_j])

        for b, (_, _) in enumerate(self._js_G):
            self.register_buffer(f"clebsch_gordan_{b}", _cg[b])

    @staticmethod
    def _coeff(cg, irrepmaps, id_coeffs):
        coeff = [
            torch.einsum("nmsi,kji,tjy->kstnmy", cg, irrepmaps[t], id_coeffs[t])
            for t in range(len(irrepmaps))
        ]

        coeff = torch.cat(coeff, dim=0)
        return coeff

    def _coeff_is_empty(self, idx_basis: int, idx_cg_j: int) -> bool:
        # Shape-only test, so it is safe to evaluate before the fused map exists.
        j_star = self.js[idx_basis]
        _j_cg, _ = self._js_G[idx_cg_j]
        return not any(
            self._irrepmap.dim(self._j_stars_restriction[j_star][t][0], _j_cg)
            for t in range(getattr(self, f"nr_restrictions_{idx_basis}"))
        )

    def _n_cg(self) -> int:
        return len(self._js_G)

    def _coeff_reference(self, idx: int, idx_cg_j: int) -> torch.Tensor:
        """Reference implementation; ``coeff`` serves these values from the fused map."""
        opt_einsum.enabled = False
        j_star = self.js[idx]
        _j_cg, _ = self._js_G[idx_cg_j]
        cg = getattr(self, f"clebsch_gordan_{idx_cg_j}")
        Y_size = self.basis.group.irrep(*j_star).size
        coeff = [
            torch.einsum(
                # 'nmsi,kji,jyt->nmksty',
                "nmsi,kji,tjy->kstnmy",
                cg,
                # c^jj'
                self._irrepmap(self._j_stars_restriction[j_star][t][0], _j_cg),
                getattr(self, f"id_coeffs_{idx}_{t}"),
            ).reshape((-1, self.out_irrep.size, self.in_irrep.size, Y_size))
            for t in range(getattr(self, f"nr_restrictions_{idx}"))
        ]

        coeff = torch.cat(coeff, dim=0)
        opt_einsum.enabled = True

        return coeff.view(-1, *coeff.shape[-3:])

    def _cache_cg_and_id_coeffs(self):
        cgs, id_coeffs = [], []
        indices = {}
        start, start_2 = 0, 0
        for b_star_basis, j_star_basis in enumerate(self.js):
            for b_cg, (_j_cg, _jJl) in enumerate(self._js_G):
                for t_ in range(getattr(self, f"nr_restrictions_{b_star_basis}")):
                    j_restrict = self._j_stars_restriction[j_star_basis][t_][0]
                    id_coeff = getattr(self, f"id_coeffs_{b_star_basis}_{t_}")
                    irrep_dim = self._irrepmap.dim(j_restrict, _j_cg)
                    if irrep_dim == 0:
                        continue
                    cg = getattr(self, f"clebsch_gordan_{b_cg}").permute(3, 0, 1, 2)
                    for s_ in range(_jJl):
                        key = (j_star_basis, _j_cg, t_, s_)
                        i, n, m, s = cg.shape
                        t, j, y = id_coeff.shape
                        cgs.append(cg[:, :, :, s_].reshape(i, n * m))
                        id_coeffs.append(
                            torch.cat(
                                [
                                    id_coeff.permute(1, 0, 2).view(j, t * y)
                                    for _ in range(irrep_dim)
                                ]
                            )
                        )

                        dim = irrep_dim * j
                        dim2 = t * y

                        end, end_2 = start + dim, start_2 + dim2
                        indices[key] = ((start, end), (start_2, end_2))
                        start, start_2 = end, end_2

        cg_block = torch.cat(cgs)
        id_coeffs_block = torch.block_diag(*id_coeffs)
        self._cg_block, self._id_coeffs_block, self._coeff_indices = (
            cg_block,
            id_coeffs_block,
            indices,
        )

    # def sample_harmonics(
    #     self, points: Dict[Tuple, torch.Tensor], out: Dict[Tuple, torch.Tensor] = None
    # ) -> Dict[Tuple, torch.Tensor]:
    #     if out is None:
    #         out = {
    #             j_star: torch.zeros(
    #                 (
    #                     points[j_star].shape[0],
    #                     self.dim_harmonic(j_star),
    #                     self.shape[0],
    #                     self.shape[1],
    #                 ),
    #                 device=points[j_star].device,
    #                 dtype=points[j_star].dtype,
    #             )
    #             for j_star in self.js
    #         }

    #     for j_star in self.js:
    #         if j_star in out:
    #             assert out[j_star].shape == (
    #                 points[j_star].shape[0],
    #                 self.dim_harmonic(j_star),
    #                 self.shape[0],
    #                 self.shape[1],
    #             )

    #     points_cached = getattr(self, "points_cached", None)
    #     if (
    #         points_cached is None
    #         or points_cached[self.js[0]].device != points[self.js[0]].device
    #         or points_cached.keys() != points.keys()
    #         or not all(torch.equal(points_cached[j], points[j]) for j in points_cached)
    #     ):
    #         self.points_cached = points
    #         self._cache_cg_and_id_coeffs()
    #     irrepmaps = []
    #     indices = {}
    #     start, start_2 = 0, 0

    #     for b_star_basis, j_star_basis in enumerate(self.js):
    #         # Ys = points[j_star_basis]
    #         # # if j_star_basis not in out:
    #         # #     continue
    #         for b_cg, (_j_cg, _jJl) in enumerate(self._js_G):
    #             for t_ in range(getattr(self, f"nr_restrictions_{b_star_basis}")):
    #                 j_restrict = self._j_stars_restriction[j_star_basis][t_][0]
    #                 # id_coeff = getattr(self, f"id_coeffs_{b_star_basis}_{t_}")
    #                 if self._irrepmap.dim(j_restrict, _j_cg) == 0:
    #                     continue
    #                 irrepmap = self._irrepmap(j_restrict, _j_cg)
    #                 for s_ in range(_jJl):
    #                     # key = (j_star_basis, _j_cg, t_, s_)
    #                     # i, n, m, s = cg.shape
    #                     k, j, i = irrepmap.shape
    #                     irrepmaps.append(irrepmap.view(k * j, i))

    #     irrepmaps_block = torch.block_diag(*irrepmaps)  # .to_sparse()

    #     # o=kj, p=nm, s=ty -> (nm)(ty)(kj)
    #     opt_einsum.enabled = False
    #     tmp2 = torch.einsum(
    #         "oi,ip,os->pso", irrepmaps_block, self._cg_block, self._id_coeffs_block
    #     )
    #     opt_einsum.enabled = True

    #     # intermediate = torch.sparse.mm(irrepmaps_block.to_sparse(), cg_block)

    #     # tmp3 = torch.sparse.mm(id_coeffs_block.to_sparse(), intermediate)
    #     # tmp3 = tmp3.to_dense().permute(1, 2, 0)
    #     # print(tmp2)
    #     # print(
    #     #     cg_block.shape,
    #     #     irrepmaps_block.shape,
    #     #     tmp.shape,
    #     #     tmp2.shape,
    #     #     id_coeffs_block.shape,
    #     # )

    #     # print(irrepmaps_block.shape, cg_block.shape)
    #     for b_star_basis, j_star_basis in enumerate(self.js):
    #         # breakpoint()
    #         if j_star_basis not in out:
    #             continue
    #         Y_size = self.basis.group.irrep(*j_star_basis).size
    #         p = 0
    #         Ys = points[j_star_basis]

    #         for b_cg, (_j_cg, _jJl) in enumerate(self._js_G):
    #             coeff = []
    #             for t_ in range(getattr(self, f"nr_restrictions_{b_star_basis}")):
    #                 j_restrict = self._j_stars_restriction[j_star_basis][t_][0]
    #                 j = self.group.irrep(*j_restrict).size
    #                 # id_coeff = getattr(self, f"id_coeffs_{b_star_basis}_{t_}")
    #                 irrep_dim = self._irrepmap.dim(j_restrict, _j_cg)
    #                 if irrep_dim == 0:
    #                     continue
    #                 # cg = getattr(self, f"clebsch_gordan_{b_cg}")  # .permute(3, 0, 1, 2)
    #                 coeff2 = []

    #                 for s_ in range(_jJl):
    #                     # t, j, _ = id_coeff.shape
    #                     key = (j_star_basis, _j_cg, t_, s_)
    #                     (start, end), (start_2, end_2) = self._coeff_indices[key]
    #                     thing = tmp2[:, start_2:end_2, start:end]
    #                     # thing2 = tmp[start:end].reshape(k, j, n, m)
    #                     # thing2 = torch.einsum("kjnm, tjy->ktnmy", thing2, id_coeff)
    #                     # print(tmp2[:, :, start:end], start_2 - end_2)
    #                     # print(thing)
    #                     # nmtykj -> ktnmy
    #                     thing = thing.view(
    #                         self.out_irrep.size,
    #                         self.in_irrep.size,
    #                         -1,
    #                         Y_size,
    #                         irrep_dim,
    #                         j,
    #                     ).permute(4, 2, 0, 1, 3, 5)
    #                     coeff2.append(thing)
    #                 # sktnmy to kstnmy
    #                 coeff2 = torch.stack(coeff2, dim=0).transpose(0, 1).sum(-1)
    #                 coeff.append(coeff2)
    #             if coeff:
    #                 coeff = torch.cat(coeff, dim=0)
    #                 coeff = coeff.view(-1, *coeff.shape[-3:])
    #                 # coeff_old = self.coeff(b_star_basis, b_cg)
    #                 # # print(coeff.shape, coeff_old.shape)
    #                 # assert torch.allclose(coeff, coeff_old, atol=0.001)
    #                 d = coeff.shape[0]
    #                 # print(out[j_basis].shape)
    #                 out[j_star_basis].view(
    #                     (
    #                         Ys.shape[0],
    #                         self.dim_harmonic(j_star_basis) // Ys.shape[1],
    #                         Ys.shape[1],
    #                         self.out_irrep.size,
    #                         self.in_irrep.size,
    #                     )
    #                 )[:, p : p + d, ...] += torch.einsum(
    #                     "lmny,qiy->qlimn",
    #                     coeff,
    #                     Ys,
    #                 )
    #                 p += d

    #     # for b_star_basis, j_star_basis in enumerate(self.js):
    #     #     if j_star_basis not in out:
    #     #         continue

    #     #     p = 0
    #     #     Ys = points[j_star_basis]
    #     #     for b_cg, (_j_cg, _) in enumerate(self._js_G):
    #     #         coeff = self.coeff(b_star_basis, b_cg)

    #     #         d = coeff.shape[0]
    #     #         # print(out[j_basis].shape)
    #     #         out[j_star_basis].view(
    #     #             (
    #     #                 Ys.shape[0],
    #     #                 self.dim_harmonic(j_star_basis) // Ys.shape[1],
    #     #                 Ys.shape[1],
    #     #                 self.out_irrep.size,
    #     #                 self.in_irrep.size,
    #     #             )
    #     #         )[:, p : p + d, ...] += torch.einsum(
    #     #             "lmno,qio->qlimn",
    #     #             coeff,
    #     #             Ys,
    #     #         )
    #     #         p += d
    #     return out

    def sample_harmonics(
        self, points: Dict[Tuple, torch.Tensor], out: Dict[Tuple, torch.Tensor] = None
    ) -> Dict[Tuple, torch.Tensor]:
        if out is None and _sbs.OUT_OF_PLACE_ASSEMBLY:
            return self._sample_harmonics_new(points)
        if out is None:
            out = {
                j_star: torch.zeros(
                    (
                        points[j_star].shape[0],
                        self.dim_harmonic(j_star),
                        self.shape[0],
                        self.shape[1],
                    ),
                    device=points[j_star].device,
                    dtype=points[j_star].dtype,
                )
                for j_star in self.js
            }

        for j_star in self.js:
            if j_star in out:
                assert out[j_star].shape == (
                    points[j_star].shape[0],
                    self.dim_harmonic(j_star),
                    self.shape[0],
                    self.shape[1],
                )

        for b_star_basis, j_star_basis in enumerate(self.js):
            if j_star_basis not in out:
                continue

            # One contiguous view of every coefficient block for this harmonic out of
            # the fused constant map, then a single einsum -- no per-block
            # reconstruction and no concatenation. See _CoeffFusionMixin.
            Ys = points[j_star_basis]
            group = self._coeff_group(b_star_basis, Ys.device)
            if group is None:
                continue
            coeff_all = group.view(-1, self.out_irrep.size, self.in_irrep.size, Ys.shape[2])
            out[j_star_basis].view(
                (
                    Ys.shape[0],
                    self.dim_harmonic(j_star_basis) // Ys.shape[1],
                    Ys.shape[1],
                    self.out_irrep.size,
                    self.in_irrep.size,
                )
            )[:] += torch.einsum("lmno,qio->qlimn", coeff_all, Ys)

        return out

    def dim_harmonic(self, j: Tuple) -> int:
        if j in self._dim_harmonics:
            return self.basis.multiplicity(j) * self._dim_harmonics[j]
        else:
            return 0

    def attrs_j_iter(self, j_star: Tuple) -> Iterable:
        if self.dim_harmonic(j_star) == 0:
            return

        idx = self._start_index[j_star]

        steerable_basis_j_attr = list(self.basis.steerable_attrs_j_iter(j_star))

        j_attr = {
            "irrep:" + k: v
            for k, v in self.basis.group.irrep(*j_star).attributes.items()
        }

        count = 0
        for j, _jj in self._j_stars_restriction[j_star]:
            for _j_cg, _ in self._js_G:
                for k in range(self._irrepmap.dim(j, _j_cg)):
                    for s in range(self._jJl[_j_cg]):
                        for t in range(_jj):
                            for i, attr_i in enumerate(steerable_basis_j_attr):
                                attr = j_attr.copy()
                                attr.update(**attr_i)
                                attr["idx"] = idx
                                attr["j"] = j_star
                                attr["_j"] = _jj
                                attr["i"] = i
                                attr["t"] = t
                                attr["s"] = s
                                attr["k"] = k

                                assert idx < self.dim
                                assert count < self.dim_harmonic(j_star), (
                                    count,
                                    self.dim_harmonic(j_star),
                                )

                                idx += 1
                                count += 1

                                yield attr

        assert count == self.dim_harmonic(j_star), (count, self.dim_harmonic(j_star))

    def attrs_j(self, j_star: Tuple, idx) -> Dict:
        assert 0 <= idx < self.dim_harmonic(j_star)

        full_idx = self._start_index[j_star] + idx

        dim = self.basis.multiplicity(j_star)

        for j, j_starj in self._j_stars_restriction[j_star]:
            _jJl = self.group._clebsh_gordan_coeff(self.n, self.m, j).shape[2]
            K = 1  # self.group.irrep(*_j).sum_of_squares_constituents

            d = j_starj * _jJl * K * dim

            if idx >= d:
                idx -= d
            else:
                break

        i = idx % dim
        attr_i = self.basis.steerable_attrs_j(j_star, i)

        attr = {
            "irrep:" + k: v
            for k, v in self.basis.group.irrep(*j_star).attributes.items()
        }
        attr.update(**attr_i)
        attr["idx"] = full_idx
        attr["j"] = j_star
        attr["_j"] = j
        attr["i"] = i
        attr["t"] = (idx // dim) % j_starj
        attr["s"] = (idx // (dim * j_starj)) % _jJl
        attr["k"] = idx // (dim * j_starj * _jJl)
        return attr

    def __getitem__(self, idx):
        assert 0 <= idx < self.dim

        i = idx
        for j_star in self.js:
            dim = self.dim_harmonic(j_star)
            if i < dim:
                break
            else:
                i -= dim

        return self.attrs_j(j_star, i)

    def __iter__(self) -> Iterable:
        for j_star in self.js:
            for attr in self.attrs_j_iter(j_star):
                yield attr
        # return chain(self.attrs_j_iter(j) for j in self.js)

    def __eq__(self, other):
        if not isinstance(other, RestrictedWignerEckartBasis):
            return False
        elif (
            self.basis != other.basis
            or self.sg_id != other.sg_id
            or self.in_irrep != other.in_irrep
            or self.out_irrep != other.out_irrep
            or self.layer_id != other.layer_id
        ):
            # TODO check isomorphism too!
            return False
        elif len(self.js) != len(other.js):
            return False
        else:
            for b, (j_star, i) in enumerate(zip(self.js, other.js)):
                if j_star != i or not torch.allclose(self.coeff(b), other.coeff(b)):
                    return False
            return True

    def __hash__(self):
        return (
            hash(self.basis)
            + hash(self.sg_id)
            + hash(self.in_irrep)
            + hash(self.out_irrep)
            + hash(tuple(self.js))
            + hash(self.layer_id)
        )

    _cached_instances = {}

    @classmethod
    def _generator(
        cls,
        basis: SteerableFiltersBasis,
        psi_in: Union[IrreducibleRepresentation, Tuple],
        psi_out: Union[IrreducibleRepresentation, Tuple],
        **kwargs,
    ) -> "IrrepBasis":
        assert len(kwargs) == 3
        assert "sg_id" in kwargs
        assert "layer_id" in kwargs
        assert "mapping_kwargs" in kwargs
        sg_id = kwargs["sg_id"]
        layer_id = kwargs["layer_id"]
        mapping_kwargs = kwargs["mapping_kwargs"]

        G, _, _ = basis.group.subgroup(kwargs["sg_id"])
        psi_in = G.irrep(*G.get_irrep_id(psi_in))
        psi_out = G.irrep(*G.get_irrep_id(psi_out))

        key = (basis, psi_in.id, psi_out.id, kwargs["sg_id"], layer_id)

        if key not in cls._cached_instances:
            cls._cached_instances[key] = LearnableRestrictedWignerEckartBasis(
                basis,
                sg_id=sg_id,
                in_irrep=psi_in,
                out_irrep=psi_out,
                layer_id=layer_id,
                **mapping_kwargs,
            )

        return cls._cached_instances[key]


class LearnableRestrictedWignerEckartBasisOLD(IrrepBasis):
    def __init__(
        self,
        basis: SteerableFiltersBasis,
        sg_id: Tuple,
        in_irrep: Union[str, IrreducibleRepresentation, int],
        out_irrep: Union[str, IrreducibleRepresentation, int],
        layer_id: int = None,
    ):
        r"""

        Solves the kernel constraint for a pair of input and output :math:`G`-irreps by using the Wigner-Eckart theorem
        described in Theorem 2.1 of
        `A Program to Build E(N)-Equivariant Steerable CNNs  <https://openreview.net/forum?id=WE4qe9xlnQw>`_.
        This method implicitly constructs the required :math:`G`-steerable basis for scalar functions on the base space
        from a :math:`G'`-steerable basis, with :math:`G' > G` a larger group, according to Equation 5 from the same
        paper.

        The equivariance group :math:`G < G'` is identified by the input id ``sg_id``.

        .. warning::
            Note that the group :math:`G'` associated with ``basis`` is generally not the same as the group :math:`G`
            associated with ``in_irrep`` and ``out_irrep`` and which the resulting kernel basis is equivariant to.

        Args:
            basis (SteerableFiltersBasis): :math:`G'`-steerable basis for scalar filters
            sg_id (tuple): id of :math:`G` as a subgroup of :math:`G'`.
            in_repr (IrreducibleRepresentation): the input `G`-irrep
            out_repr (IrreducibleRepresentation): the output `G`-irrep

        """
        self.layer_id = layer_id

        # the larger group G'
        _G = basis.group

        G = _G.subgroup(sg_id)[0]
        # Group: the smaller equivariance group G
        self.group = G
        self.sg_id = sg_id

        in_irrep = G.irrep(*G.get_irrep_id(in_irrep))
        out_irrep = G.irrep(*G.get_irrep_id(out_irrep))

        assert in_irrep.group == G
        assert out_irrep.group == G
        assert in_irrep.group == out_irrep.group

        self.m = in_irrep.id
        self.n = out_irrep.id

        # irreps of G in the decomposition of the tensor product of in_irrep and out_irrep
        _js_G = [j for j, _ in G._tensor_product_irreps(self.m, self.n)]

        _js = set()
        _js_restriction = defaultdict(list)

        # for each harmonic j' to consider
        for _j in set(_j for _j, _ in basis.js):
            if basis.multiplicity(_j) == 0:
                continue

            # restrict the corresponding G' irrep j' to G
            _j_G = _G.irrep(*_j).restrict(sg_id)

            # for each G-irrep j in the tensor product decomposition of in_irrep and out_irrep
            for j in _js_G:
                # irrep-decomposition coefficients of j in j'
                id_coeff = []
                p = 0
                # for each G-irrep i in the restriction of j' to G
                for i in _j_G.irreps:
                    size = G.irrep(*i).size
                    # if the restricted irrep contains one of the irreps in the tensor product
                    if i == j:
                        id_coeff.append(_j_G.change_of_basis_inv[p : p + size, :])

                    p += size

                # if the G irrep j appears in the restriction of the G'-irrep j',
                # store its irrep-decomposition coefficients
                if len(id_coeff) > 0:
                    id_coeff = np.stack(id_coeff, axis=-1)
                    _js.add(_j)
                    _js_restriction[_j].append((j, id_coeff))

        _js = sorted(list(_js))

        # self._js_restriction = {}
        # self._dim_harmonics = {}
        # _coeffs = {}
        # dim = 0
        # for _j in _js:
        #     Y_size = _G.irrep(*_j).size
        #     coeff = [
        #         torch.einsum(
        #             # 'nmsi,kji,jyt->nmksty',
        #             "nmsi,kji,jyt->kstnmy",
        #             torch.tensor(
        #                 G._clebsh_gordan_coeff(self.n, self.m, j), dtype=torch.float32
        #             ),
        #             torch.tensor(G.irrep(*j).endomorphism_basis(), dtype=torch.float32),
        #             torch.tensor(id_coeff, dtype=torch.float32),
        #         ).reshape((-1, out_irrep.size, in_irrep.size, Y_size))
        #         for j, id_coeff in _js_restriction[_j]
        #     ]
        #     _coeffs[_j] = torch.cat(coeff, dim=0)
        # self._js_restriction[_j] = [
        #     (j, id_coeff.shape[2]) for j, id_coeff in _js_restriction[_j]
        # ]
        # self._dim_harmonics[_j] = _coeffs[_j].shape[0]
        # dim += self._dim_harmonics[_j] * basis.multiplicity(_j)

        # _cg = []
        _c = []
        # _id_coeffs = []
        _clebsch_id_coeff = []
        self._dim_harmonics = {}
        self._js_restriction = {}
        dim = 0
        for _j in _js:
            Y_size = _G.irrep(*_j).size
            _clebsch_id_coeff.append(
                [
                    torch.einsum(
                        "nmsi,jyt->snmityj",
                        torch.tensor(
                            G._clebsh_gordan_coeff(self.n, self.m, j),
                            dtype=torch.float32,
                        ),
                        torch.tensor(id_coeff, dtype=torch.float32),
                    )
                    for j, id_coeff in _js_restriction[_j]
                ]
            )
            # _cg.append(
            #     [
            #         torch.tensor(
            #             G._clebsh_gordan_coeff(self.n, self.m, j),
            #             dtype=torch.float32,
            #         )
            #         for j, _ in _js_restriction[_j]
            #     ]
            # )

            # _id_coeffs.append(
            #     [
            #         torch.tensor(id_coeff, dtype=torch.float32)
            #         for _, id_coeff in _js_restriction[_j]
            #     ]
            # )

            _c.append(
                [
                    torch.nn.Parameter(
                        torch.tensor(
                            G.irrep(*j).endomorphism_basis(), dtype=torch.float32
                        )
                    )
                    for j, _ in _js_restriction[_j]
                ]
            )

            self._js_restriction[_j] = [
                (j, id_coeff.shape[2]) for j, id_coeff in _js_restriction[_j]
            ]
            s, n, m, i, t, y, j = _clebsch_id_coeff[-1][-1].shape
            # n, m, s, i = _cg[-1][-1].shape
            # j, y, t = _id_coeffs[-1][-1].shape
            k, j, i = _c[-1][-1].shape
            out = int(k * s * t * n * m * y / (out_irrep.size * in_irrep.size * Y_size))
            self._dim_harmonics[_j] = len(_js_restriction[_j]) * out
            dim += self._dim_harmonics[_j] * basis.multiplicity(_j)

        super(LearnableRestrictedWignerEckartBasis, self).__init__(
            basis, in_irrep, out_irrep, dim, harmonics=_js
        )

        self._c = torch.nn.ParameterDict(
            {
                f"equivariance layer {self.layer_id} restrict {(_j, i)}": _c[k][i]
                for k, _j in enumerate(_js)
                for i in range(len(_js_restriction[_j]))
            }
        )

        # SteerableFiltersBasis: a `G'`-steerable basis for scalar functions over the base space, for the larger
        # group `G' > G`
        self.basis = basis

        for b, _j in enumerate(self.js):
            setattr(self, f"nr_restrictions_{b}", len(_clebsch_id_coeff[b]))
            # setattr(self, f"nr_restrictions_{b}", len(_id_coeffs[b]))
            # self.register_buffer(f"coeff_{b}", _coeffs[_j])
            for i in range(len(_js_restriction[_j])):
                self.register_buffer(
                    f"clebsch_id_coeff_{b}_{i}", _clebsch_id_coeff[b][i]
                )

                # self.register_buffer(f"id_coeffs_{b}_{i}", _id_coeffs[b][i])
                # self.register_buffer(f"clebsch_gordan_{b}_{i}", _cg[b][i])

    def coeff(self, idx: int) -> torch.Tensor:
        _j = self.js[idx]
        Y_size = self.basis.group.irrep(*_j).size

        coeff = [
            torch.einsum(
                "snmityj, kji -> kstnmy",
                getattr(self, f"clebsch_id_coeff_{idx}_{i}"),
                self._c[f"equivariance layer {self.layer_id} restrict {(_j, i)}"],
            ).reshape((-1, self.out_irrep.size, self.in_irrep.size, Y_size))
            for i in range(getattr(self, f"nr_restrictions_{idx}"))
        ]

        # coeff = [
        #     torch.einsum(
        #         # 'nmsi,kji,jyt->nmksty',
        #         "nmsi,kji,jyt->kstnmy",
        #         getattr(self, f"clebsch_gordan_{idx}_{i}"),
        #         self._c[str((_j, i))],
        #         getattr(self, f"id_coeffs_{idx}_{i}"),
        #     ).reshape((-1, self.out_irrep.size, self.in_irrep.size, Y_size))
        #     for i in range(getattr(self, f"nr_restrictions_{idx}"))
        # ]
        coeff = torch.cat(coeff, dim=0)
        return coeff
        # return getattr(self, f"coeff_{idx}")

    def sample_harmonics(
        self, points: Dict[Tuple, torch.Tensor], out: Dict[Tuple, torch.Tensor] = None
    ) -> Dict[Tuple, torch.Tensor]:
        if out is None:
            out = {
                j: torch.zeros(
                    (
                        points[j].shape[0],
                        self.dim_harmonic(j),
                        self.shape[0],
                        self.shape[1],
                    ),
                    device=points[j].device,
                    dtype=points[j].dtype,
                )
                for j in self.js
            }

        for j in self.js:
            if j in out:
                assert out[j].shape == (
                    points[j].shape[0],
                    self.dim_harmonic(j),
                    self.shape[0],
                    self.shape[1],
                )

        for b, j in enumerate(self.js):
            if j not in out:
                continue
            coeff = self.coeff(b)

            Ys = points[j]
            out[j].view(
                (
                    Ys.shape[0],
                    coeff.shape[0],
                    Ys.shape[1],
                    self.out_irrep.size,
                    self.in_irrep.size,
                )
            )[:] = torch.einsum(
                "dpnm,sim->sdipn",
                coeff,
                Ys,
            )

        return out

    def dim_harmonic(self, j: Tuple) -> int:
        if j in self._dim_harmonics:
            return self.basis.multiplicity(j) * self._dim_harmonics[j]
        else:
            return 0

    def attrs_j_iter(self, j: Tuple) -> Iterable:
        if self.dim_harmonic(j) == 0:
            return

        idx = self._start_index[j]

        steerable_basis_j_attr = list(self.basis.steerable_attrs_j_iter(j))

        j_attr = {
            "irrep:" + k: v for k, v in self.basis.group.irrep(*j).attributes.items()
        }

        count = 0
        for _j, _jj in self._js_restriction[j]:
            _jJl = self.group._clebsh_gordan_coeff(self.n, self.m, _j).shape[2]
            K = self.group.irrep(*_j).sum_of_squares_constituents

            for k in range(K):
                for s in range(_jJl):
                    for t in range(_jj):
                        for i, attr_i in enumerate(steerable_basis_j_attr):
                            attr = j_attr.copy()
                            attr.update(**attr_i)
                            attr["idx"] = idx
                            attr["j"] = j
                            attr["_j"] = _j
                            attr["i"] = i
                            attr["t"] = t
                            attr["s"] = s
                            attr["k"] = k

                            assert idx < self.dim
                            assert count < self.dim_harmonic(j), (
                                count,
                                self.dim_harmonic(j),
                            )

                            idx += 1
                            count += 1

                            yield attr

        assert count == self.dim_harmonic(j), (count, self.dim_harmonic(j))

    def attrs_j(self, j: Tuple, idx) -> Dict:
        assert 0 <= idx < self.dim_harmonic(j)

        full_idx = self._start_index[j] + idx

        dim = self.basis.multiplicity(j)

        for _j, _jj in self._js_restriction[j]:
            _jJl = self.group._clebsh_gordan_coeff(self.n, self.m, _j).shape[2]
            K = 1  # self.group.irrep(*_j).sum_of_squares_constituents

            d = _jj * _jJl * K * dim

            if idx >= d:
                idx -= d
            else:
                break

        i = idx % dim
        attr_i = self.basis.steerable_attrs_j(j, i)

        attr = {
            "irrep:" + k: v for k, v in self.basis.group.irrep(*j).attributes.items()
        }
        attr.update(**attr_i)
        attr["idx"] = full_idx
        attr["j"] = j
        attr["_j"] = _j
        attr["i"] = i
        attr["t"] = (idx // dim) % _jj
        attr["s"] = (idx // (dim * _jj)) % _jJl
        attr["k"] = idx // (dim * _jj * _jJl)
        return attr

    def __getitem__(self, idx):
        assert 0 <= idx < self.dim

        i = idx
        for j in self.js:
            dim = self.dim_harmonic(j)
            if i < dim:
                break
            else:
                i -= dim

        return self.attrs_j(j, i)

    def __iter__(self) -> Iterable:
        for j in self.js:
            for attr in self.attrs_j_iter(j):
                yield attr
        # return chain(self.attrs_j_iter(j) for j in self.js)

    def __eq__(self, other):
        if not isinstance(other, RestrictedWignerEckartBasis):
            return False
        elif (
            self.basis != other.basis
            or self.sg_id != other.sg_id
            or self.in_irrep != other.in_irrep
            or self.out_irrep != other.out_irrep
            or self.layer_id != other.layer_id
        ):
            # TODO check isomorphism too!
            return False
        elif len(self.js) != len(other.js):
            return False
        else:
            for b, (j, i) in enumerate(zip(self.js, other.js)):
                if j != i or not torch.allclose(self.coeff(b), other.coeff(b)):
                    return False
            return True

    def __hash__(self):
        print(hash(self.sg_id))
        return (
            hash(self.basis)
            + hash(self.sg_id)
            + hash(self.in_irrep)
            + hash(self.out_irrep)
            + hash(tuple(self.js))
            + hash(self.layer_id)
        )

    _cached_instances = {}

    @classmethod
    def _generator(
        cls,
        basis: SteerableFiltersBasis,
        psi_in: Union[IrreducibleRepresentation, Tuple],
        psi_out: Union[IrreducibleRepresentation, Tuple],
        **kwargs,
    ) -> "IrrepBasis":
        assert len(kwargs) == 2
        assert "sg_id" in kwargs
        assert "layer_id" in kwargs
        layer_id = kwargs["layer_id"]

        G, _, _ = basis.group.subgroup(kwargs["sg_id"])
        psi_in = G.irrep(*G.get_irrep_id(psi_in))
        psi_out = G.irrep(*G.get_irrep_id(psi_out))

        key = (basis, psi_in.id, psi_out.id, kwargs["sg_id"], layer_id)

        if key not in cls._cached_instances:
            cls._cached_instances[key] = LearnableRestrictedWignerEckartBasis(
                basis,
                sg_id=kwargs["sg_id"],
                in_irrep=psi_in,
                out_irrep=psi_out,
                layer_id=layer_id,
            )

        return cls._cached_instances[key]


class WignerEckartBasis(IrrepBasis):
    def __init__(
        self,
        basis: SteerableFiltersBasis,
        in_irrep: Union[str, IrreducibleRepresentation, int],
        out_irrep: Union[str, IrreducibleRepresentation, int],
    ):
        r"""

        Solves the kernel constraint for a pair of input and output :math:`G`-irreps by using the Wigner-Eckart theorem
        described in Theorem 2.1 of
        `A Program to Build E(N)-Equivariant Steerable CNNs <https://openreview.net/forum?id=WE4qe9xlnQw>`_
        (see also
        `A Wigner-Eckart Theorem for Group Equivariant Convolution Kernels <https://arxiv.org/abs/2010.10952>`_
        ).
        The method relies on a :math:`G`-Steerable basis of scalar functions over the base space.

        Args:
            basis (SteerableFiltersBasis): a `G`-steerable basis for scalar functions over the base space
            in_repr (IrreducibleRepresentation): the input irrep
            out_repr (IrreducibleRepresentation): the output irrep

        """

        group = basis.group

        in_irrep = group.irrep(*group.get_irrep_id(in_irrep))
        out_irrep = group.irrep(*group.get_irrep_id(out_irrep))

        assert in_irrep.group == group
        assert out_irrep.group == group
        assert in_irrep.group == out_irrep.group

        self.m = in_irrep.id
        self.n = out_irrep.id

        _js = group._tensor_product_irreps(self.m, self.n)

        _js = [(j, jJl) for j, jJl in _js if basis.multiplicity(j) > 0]

        dim = 0
        self._dim_harmonics = {}
        self._jJl = {}
        for j, jJl in _js:
            self._dim_harmonics[j] = (
                basis.multiplicity(j)
                * jJl
                * group.irrep(*j).sum_of_squares_constituents
            )
            self._jJl[j] = jJl
            dim += self._dim_harmonics[j]

        super(WignerEckartBasis, self).__init__(
            basis, in_irrep, out_irrep, dim, harmonics=[_j for _j, _ in _js]
        )

        # SteerableFiltersBasis: a `G`-steerable basis for scalar functions over the base space
        self.basis = basis

        _coeff = [
            torch.einsum(
                # 'mnsi,koi->mnkso',
                "mnsi,koi->ksmno",
                torch.tensor(
                    group._clebsh_gordan_coeff(self.n, self.m, j), dtype=torch.float32
                ),
                torch.tensor(group.irrep(*j).endomorphism_basis(), dtype=torch.float32),
            )
            for j in self.js
        ]

        for b, j in enumerate(self.js):
            coeff = _coeff[b]
            assert self._jJl[j] == coeff.shape[1]
            self.register_buffer(f"coeff_{b}", coeff)

    def coeff(self, idx: int) -> torch.Tensor:
        return getattr(self, f"coeff_{idx}")

    def sample_harmonics(
        self, points: Dict[Tuple, torch.Tensor], out: Dict[Tuple, torch.Tensor] = None
    ) -> Dict[Tuple, torch.Tensor]:
        if out is None:
            out = {
                j: torch.zeros(
                    (
                        points[j].shape[0],
                        self.dim_harmonic(j),
                        self.shape[0],
                        self.shape[1],
                    ),
                    device=points[j].device,
                    dtype=points[j].dtype,
                )
                for j in self.js
            }

        for j in self.js:
            if j in out:
                assert out[j].shape == (
                    points[j].shape[0],
                    self.dim_harmonic(j),
                    self.shape[0],
                    self.shape[1],
                ), (
                    out[j].shape,
                    points[j].shape[0],
                    self.dim_harmonic(j),
                    self.shape[0],
                    self.shape[1],
                )

        for b, j in enumerate(self.js):
            if j not in out:
                continue
            coeff = self.coeff(b)

            jJl = coeff.shape[1]

            Ys = points[j]

            out[j].view(
                (
                    Ys.shape[0],
                    self.group.irrep(*j).sum_of_squares_constituents,
                    jJl,
                    Ys.shape[1],
                    self.out_irrep.size,
                    self.in_irrep.size,
                )
            )[:] = torch.einsum(
                # 'Nnksm,miS->NnksiS',
                "kspnm,qim->qksipn",
                coeff,
                Ys,
            )

        return out

    def dim_harmonic(self, j: Tuple) -> int:
        if j in self._dim_harmonics:
            return self._dim_harmonics[j]
        else:
            return 0

    def attrs_j_iter(self, j: Tuple) -> Iterable:
        if self.dim_harmonic(j) == 0:
            return

        idx = self._start_index[j]

        j_attr = {"irrep:" + k: v for k, v in self.group.irrep(*j).attributes.items()}
        steerable_basis_j_attr = list(self.basis.steerable_attrs_j_iter(j))

        for k in range(self.group.irrep(*j).sum_of_squares_constituents):
            for s in range(self._jJl[j]):
                for i, attr_i in enumerate(steerable_basis_j_attr):
                    attr = j_attr.copy()
                    attr.update(**attr_i)
                    attr["idx"] = idx
                    attr["j"] = j
                    attr["i"] = i
                    attr["s"] = s
                    attr["k"] = k
                    idx += 1

                    yield attr

    def attrs_j(self, j: Tuple, idx) -> Dict:
        assert 0 <= idx < self.dim_harmonic(j)

        full_idx = self._start_index[j] + idx

        dim = self.basis.multiplicity(j)

        attr = {"irrep:" + k: v for k, v in self.group.irrep(*j).attributes.items()}

        i = idx % dim
        attr_i = self.basis.steerable_attrs_j(j, i)

        attr.update(**attr_i)
        attr["idx"] = full_idx
        attr["j"] = j
        attr["i"] = i
        attr["s"] = (idx // dim) % self._jJl[j]
        attr["k"] = idx // (dim * self._jJl[j])

        return attr

    def __getitem__(self, idx):
        assert 0 <= idx < self.dim

        i = idx
        for j in self.js:
            dim = self.dim_harmonic(j)
            if i < dim:
                break
            else:
                i -= dim

        return self.attrs_j(j, i)

    def __iter__(self):
        for j in self.js:
            for attr in self.attrs_j_iter(j):
                yield attr
        # return chain(self.attrs_j_iter(j) for j in self.js)

    def __eq__(self, other):
        if not isinstance(other, WignerEckartBasis):
            return False
        elif (
            self.basis != other.basis
            or self.in_irrep != other.in_irrep
            or self.out_irrep != other.out_irrep
        ):
            # TODO check isomorphism too!
            return False
        elif len(self.js) != len(other.js):
            return False
        else:
            for b, (j, i) in enumerate(zip(self.js, other.js)):
                if j != i or not torch.allclose(self.coeff(b), other.coeff(b)):
                    return False
            return True

    def __hash__(self):
        return (
            hash(self.basis)
            + hash(self.in_irrep)
            + hash(self.out_irrep)
            + hash(tuple(self.js))
        )

    _cached_instances = {}

    @classmethod
    def _generator(
        cls,
        basis: SteerableFiltersBasis,
        psi_in: Union[IrreducibleRepresentation, Tuple],
        psi_out: Union[IrreducibleRepresentation, Tuple],
        **kwargs,
    ) -> "IrrepBasis":
        assert len(kwargs) == 0

        psi_in = basis.group.irrep(*basis.group.get_irrep_id(psi_in))
        psi_out = basis.group.irrep(*basis.group.get_irrep_id(psi_out))

        key = (basis, psi_in.id, psi_out.id)

        if key not in cls._cached_instances:
            cls._cached_instances[key] = WignerEckartBasis(
                basis, in_irrep=psi_in, out_irrep=psi_out
            )
        return cls._cached_instances[key]


class RestrictedWignerEckartBasis(IrrepBasis):
    def __init__(
        self,
        basis: SteerableFiltersBasis,
        sg_id: Tuple,
        in_irrep: Union[str, IrreducibleRepresentation, int],
        out_irrep: Union[str, IrreducibleRepresentation, int],
    ):
        r"""

        Solves the kernel constraint for a pair of input and output :math:`G`-irreps by using the Wigner-Eckart theorem
        described in Theorem 2.1 of
        `A Program to Build E(N)-Equivariant Steerable CNNs  <https://openreview.net/forum?id=WE4qe9xlnQw>`_.
        This method implicitly constructs the required :math:`G`-steerable basis for scalar functions on the base space
        from a :math:`G'`-steerable basis, with :math:`G' > G` a larger group, according to Equation 5 from the same
        paper.

        The equivariance group :math:`G < G'` is identified by the input id ``sg_id``.

        .. warning::
            Note that the group :math:`G'` associated with ``basis`` is generally not the same as the group :math:`G`
            associated with ``in_irrep`` and ``out_irrep`` and which the resulting kernel basis is equivariant to.

        Args:
            basis (SteerableFiltersBasis): :math:`G'`-steerable basis for scalar filters
            sg_id (tuple): id of :math:`G` as a subgroup of :math:`G'`.
            in_repr (IrreducibleRepresentation): the input `G`-irrep
            out_repr (IrreducibleRepresentation): the output `G`-irrep

        """

        # the larger group G'
        _G = basis.group
        self.basis_group = _G

        G = _G.subgroup(sg_id)[0]
        # Group: the smaller equivariance group G
        self.group = G
        self.sg_id = sg_id

        in_irrep = G.irrep(*G.get_irrep_id(in_irrep))
        out_irrep = G.irrep(*G.get_irrep_id(out_irrep))

        assert in_irrep.group == G
        assert out_irrep.group == G
        assert in_irrep.group == out_irrep.group

        self.m = in_irrep.id
        self.n = out_irrep.id

        # irreps of G in the decomposition of the tensor product of in_irrep and out_irrep
        _js_G = [j for j, _ in G._tensor_product_irreps(self.m, self.n)]

        _js = set()
        _js_restriction = defaultdict(list)

        # for each harmonic j' to consider
        for _j in set(_j for _j, _ in basis.js):
            if basis.multiplicity(_j) == 0:
                continue

            # restrict the corresponding G' irrep j' to G
            _j_G = _G.irrep(*_j).restrict(sg_id)

            # for each G-irrep j in the tensor product decomposition of in_irrep and out_irrep
            for j in _js_G:
                # irrep-decomposition coefficients of j in j'
                id_coeff = []
                p = 0
                # for each G-irrep i in the restriction of j' to G
                for i in _j_G.irreps:
                    size = G.irrep(*i).size
                    # if the restricted irrep contains one of the irreps in the tensor product
                    if i == j:
                        id_coeff.append(_j_G.change_of_basis_inv[p : p + size, :])

                    p += size

                # if the G irrep j appears in the restriction of the G'-irrep j',
                # store its irrep-decomposition coefficients
                if len(id_coeff) > 0:
                    id_coeff = np.stack(id_coeff, axis=-1)
                    _js.add(_j)
                    _js_restriction[_j].append((j, id_coeff))

        _js = sorted(list(_js))

        self._js_restriction = {}
        self._dim_harmonics = {}
        _coeffs = {}
        dim = 0
        for _j in _js:
            Y_size = _G.irrep(*_j).size
            coeff = [
                torch.einsum(
                    # 'nmsi,kji,jyt->nmksty',
                    "nmsi,kji,jyt->kstnmy",
                    torch.tensor(
                        G._clebsh_gordan_coeff(self.n, self.m, j), dtype=torch.float32
                    ),
                    torch.tensor(G.irrep(*j).endomorphism_basis(), dtype=torch.float32),
                    torch.tensor(id_coeff, dtype=torch.float32),
                ).reshape((-1, out_irrep.size, in_irrep.size, Y_size))
                for j, id_coeff in _js_restriction[_j]
            ]
            _coeffs[_j] = torch.cat(coeff, dim=0)
            self._js_restriction[_j] = [
                (j, id_coeff.shape[2]) for j, id_coeff in _js_restriction[_j]
            ]
            self._dim_harmonics[_j] = _coeffs[_j].shape[0]
            dim += self._dim_harmonics[_j] * basis.multiplicity(_j)

        # self._cg = []
        # _c = []
        # self._id_coeffs = []
        # for _j in _js:
        #     Y_size = _G.irrep(*_j).size
        #     self._cg.append(
        #         [
        #             torch.tensor(
        #                 G._clebsh_gordan_coeff(self.n, self.m, j), dtype=torch.float32
        #             )
        #             for j, _ in _js_restriction[_j]
        #         ]
        #     )
        #     _c.append(
        #         [
        #             torch.nn.Parameter(
        #                 torch.tensor(
        #                     G.irrep(*j).endomorphism_basis(), dtype=torch.float32
        #                 )
        #             )
        #             for j, _ in _js_restriction[_j]
        #         ]
        #     )
        #     self._id_coeffs.append(
        #         [
        #             torch.tensor(id_coeff, dtype=torch.float32)
        #             for _, id_coeff in _js_restriction[_j]
        #         ]
        #     )

        #     self._js_restriction[_j] = [
        #         (j, id_coeff.shape[2]) for j, id_coeff in _js_restriction[_j]
        #     ]
        #     n, m, s, i = self._cg[-1][-1].shape
        #     k, j, i = _c[-1][-1].shape
        #     j, y, t = self._id_coeffs[-1][-1].shape
        #     out = int(k * s * t * n * m * y / (out_irrep.size * in_irrep.size * Y_size))
        #     self._dim_harmonics[_j] = len(_js_restriction[_j]) * out

        super(RestrictedWignerEckartBasis, self).__init__(
            basis, in_irrep, out_irrep, dim, harmonics=_js
        )

        # self._c = torch.nn.ParameterDict(
        #     {
        #         str((_j, i)): _c[k][i]
        #         for k, _j in enumerate(_js)
        #         for i in range(len(_js_restriction[_j]))
        #     }
        # )

        # SteerableFiltersBasis: a `G'`-steerable basis for scalar functions over the base space, for the larger
        # group `G' > G`
        self.basis = basis

        for b, _j in enumerate(self.js):
            self.register_buffer(f"coeff_{b}", _coeffs[_j])
            # for i in range(len(_js_restriction[_j])):
            #     self.register_buffer(f"id_coeffs_{b}_{i}", _id_coeffs[b][i])
            #     self.register_buffer(f"clebsch_gordan_{b}_{i}", _id_coeffs[b][i])

    def coeff(self, idx: int) -> torch.Tensor:
        # _j = self.js[idx]
        # Y_size = self.basis_group.irrep(*_j).size
        # coeff = [
        #     torch.einsum(
        #         # 'nmsi,kji,jyt->nmksty',
        #         "nmsi,kji,jyt->kstnmy",
        #         cg,
        #         self._c[str((_j, i))],
        #         coeff_id,
        #     ).reshape((-1, self.out_irrep.size, self.in_irrep.size, Y_size))
        #     for i, (cg, coeff_id) in enumerate(zip(self._cg[idx], self._id_coeffs[idx]))
        # ]
        # coeff = torch.cat(coeff, dim=0)
        # coeff2 =
        return getattr(self, f"coeff_{idx}")

    def sample_harmonics(
        self, points: Dict[Tuple, torch.Tensor], out: Dict[Tuple, torch.Tensor] = None
    ) -> Dict[Tuple, torch.Tensor]:
        if out is None:
            out = {
                j: torch.zeros(
                    (
                        points[j].shape[0],
                        self.dim_harmonic(j),
                        self.shape[0],
                        self.shape[1],
                    ),
                    device=points[j].device,
                    dtype=points[j].dtype,
                )
                for j in self.js
            }

        for j in self.js:
            if j in out:
                assert out[j].shape == (
                    points[j].shape[0],
                    self.dim_harmonic(j),
                    self.shape[0],
                    self.shape[1],
                )

        for b, j in enumerate(self.js):
            if j not in out:
                continue
            coeff = self.coeff(b)

            Ys = points[j]
            out[j].view(
                (
                    Ys.shape[0],
                    coeff.shape[0],
                    Ys.shape[1],
                    self.out_irrep.size,
                    self.in_irrep.size,
                )
            )[:] = torch.einsum(
                "dpnm,sim->sdipn",
                coeff,
                Ys,
            )

        return out

    def dim_harmonic(self, j: Tuple) -> int:
        if j in self._dim_harmonics:
            return self.basis.multiplicity(j) * self._dim_harmonics[j]
        else:
            return 0

    def attrs_j_iter(self, j: Tuple) -> Iterable:
        if self.dim_harmonic(j) == 0:
            return

        idx = self._start_index[j]

        steerable_basis_j_attr = list(self.basis.steerable_attrs_j_iter(j))

        j_attr = {
            "irrep:" + k: v for k, v in self.basis.group.irrep(*j).attributes.items()
        }

        count = 0
        for _j, _jj in self._js_restriction[j]:
            _jJl = self.group._clebsh_gordan_coeff(self.n, self.m, _j).shape[2]
            K = self.group.irrep(*_j).sum_of_squares_constituents

            for k in range(K):
                for s in range(_jJl):
                    for t in range(_jj):
                        for i, attr_i in enumerate(steerable_basis_j_attr):
                            attr = j_attr.copy()
                            attr.update(**attr_i)
                            attr["idx"] = idx
                            attr["j"] = j
                            attr["_j"] = _j
                            attr["i"] = i
                            attr["t"] = t
                            attr["s"] = s
                            attr["k"] = k

                            assert idx < self.dim
                            assert count < self.dim_harmonic(j), (
                                count,
                                self.dim_harmonic(j),
                            )

                            idx += 1
                            count += 1

                            yield attr

        assert count == self.dim_harmonic(j), (count, self.dim_harmonic(j))

    def attrs_j(self, j: Tuple, idx) -> Dict:
        assert 0 <= idx < self.dim_harmonic(j)

        full_idx = self._start_index[j] + idx

        dim = self.basis.multiplicity(j)

        for _j, _jj in self._js_restriction[j]:
            _jJl = self.group._clebsh_gordan_coeff(self.n, self.m, _j).shape[2]
            K = self.group.irrep(*_j).sum_of_squares_constituents

            d = _jj * _jJl * K * dim

            if idx >= d:
                idx -= d
            else:
                break

        i = idx % dim
        attr_i = self.basis.steerable_attrs_j(j, i)

        attr = {
            "irrep:" + k: v for k, v in self.basis.group.irrep(*j).attributes.items()
        }
        attr.update(**attr_i)
        attr["idx"] = full_idx
        attr["j"] = j
        attr["_j"] = _j
        attr["i"] = i
        attr["t"] = (idx // dim) % _jj
        attr["s"] = (idx // (dim * _jj)) % _jJl
        attr["k"] = idx // (dim * _jj * _jJl)
        return attr

    def __getitem__(self, idx):
        assert 0 <= idx < self.dim

        i = idx
        for j in self.js:
            dim = self.dim_harmonic(j)
            if i < dim:
                break
            else:
                i -= dim

        return self.attrs_j(j, i)

    def __iter__(self) -> Iterable:
        for j in self.js:
            for attr in self.attrs_j_iter(j):
                yield attr
        # return chain(self.attrs_j_iter(j) for j in self.js)

    def __eq__(self, other):
        if not isinstance(other, RestrictedWignerEckartBasis):
            return False
        elif (
            self.basis != other.basis
            or self.sg_id != other.sg_id
            or self.in_irrep != other.in_irrep
            or self.out_irrep != other.out_irrep
        ):
            # TODO check isomorphism too!
            return False
        elif len(self.js) != len(other.js):
            return False
        else:
            for b, (j, i) in enumerate(zip(self.js, other.js)):
                if j != i or not torch.allclose(self.coeff(b), other.coeff(b)):
                    return False
            return True

    def __hash__(self):
        return (
            hash(self.basis)
            + hash(self.sg_id)
            + hash(self.in_irrep)
            + hash(self.out_irrep)
            + hash(tuple(self.js))
        )

    _cached_instances = {}

    @classmethod
    def _generator(
        cls,
        basis: SteerableFiltersBasis,
        psi_in: Union[IrreducibleRepresentation, Tuple],
        psi_out: Union[IrreducibleRepresentation, Tuple],
        **kwargs,
    ) -> "IrrepBasis":
        assert len(kwargs) == 1
        assert "sg_id" in kwargs

        G, _, _ = basis.group.subgroup(kwargs["sg_id"])
        psi_in = G.irrep(*G.get_irrep_id(psi_in))
        psi_out = G.irrep(*G.get_irrep_id(psi_out))

        key = (basis, psi_in.id, psi_out.id, kwargs["sg_id"])

        if key not in cls._cached_instances:
            cls._cached_instances[key] = RestrictedWignerEckartBasis(
                basis,
                sg_id=kwargs["sg_id"],
                in_irrep=psi_in,
                out_irrep=psi_out,
            )

        return cls._cached_instances[key]


class LearnableWignerEckartBasisOLDOLD(IrrepBasis):
    def __init__(
        self,
        basis: SteerableFiltersBasis,
        in_irrep: Union[str, IrreducibleRepresentation, int],
        out_irrep: Union[str, IrreducibleRepresentation, int],
        layer_id: int = None,
    ):
        r"""
        Solves the kernel constraint for a pair of input and output :math:`G`-irreps by using the Wigner-Eckart theorem
        described in Theorem 2.1 of
        `A Program to Build E(N)-Equivariant Steerable CNNs <https://openreview.net/forum?id=WE4qe9xlnQw>`_
        (see also
        `A Wigner-Eckart Theorem for Group Equivariant Convolution Kernels <https://arxiv.org/abs/2010.10952>`_
        ).
        The method relies on a :math:`G`-Steerable basis of scalar functions over the base space.
        Args:
            basis (SteerableFiltersBasis): a `G`-steerable basis for scalar functions over the base space
            in_repr (IrreducibleRepresentation): the input irrep
            out_repr (IrreducibleRepresentation): the output irrep
        """
        self.layer_id = layer_id
        group = basis.group

        in_irrep = group.irrep(*group.get_irrep_id(in_irrep))
        out_irrep = group.irrep(*group.get_irrep_id(out_irrep))

        assert in_irrep.group == group
        assert out_irrep.group == group
        assert in_irrep.group == out_irrep.group

        self.m = in_irrep.id
        self.n = out_irrep.id

        # print(self.m)
        # print(self.n)
        _js = group._tensor_product_irreps(self.m, self.n)
        # print(self.m, self.n, _js)

        _js = [(j, jJl) for j, jJl in _js if basis.multiplicity(j) > 0]

        dim = 0
        self._dim_harmonics = {}
        self._jJl = {}
        for j, jJl in _js:
            self._dim_harmonics[j] = (
                basis.multiplicity(j)
                * jJl
                * 1  # group.irrep(*j).sum_of_squares_constituents
            )
            self._jJl[j] = jJl
            dim += self._dim_harmonics[j]

        super(LearnableWignerEckartBasis, self).__init__(
            basis, in_irrep, out_irrep, dim, harmonics=[_j for _j, _ in _js]
        )
        # SteerableFiltersBasis: a `G`-steerable basis for scalar functions over the base space
        self.basis = basis

        # _coeff = [
        #     torch.einsum(
        #         # 'mnsi,koi->mnkso',
        #         "mnsi,koi->ksmno",
        #         torch.tensor(
        #             group._clebsh_gordan_coeff(self.n, self.m, j), dtype=torch.float32
        #         ),
        #         torch.tensor(group.irrep(*j).endomorphism_basis(), dtype=torch.float32),
        #     )
        #     for j in self.js
        # ]

        _cg = [
            torch.tensor(
                group._clebsh_gordan_coeff(self.n, self.m, j), dtype=torch.float32
            )
            for j in self.js
        ]

        _c = dict()
        for j in self.js:
            for basis_j, jJl in self.basis.js:
                size = group.irrep(*j).size
                param = (
                    torch.tensor(
                        group.irrep(*j).endomorphism_basis(), dtype=torch.float32
                    )
                    if j == basis_j
                    else torch.zeros((1, size, size))
                )
                _c[f"equivariance layer {self.layer_id} {(j, basis_j)}"] = (
                    torch.nn.Parameter(param)
                )

        self._c2 = torch.nn.ParameterDict(_c)

        # for i, _ in enumerate(_cg):
        #     print(_cg[i], _cg[i].shape)
        #     # _cg[i] = torch.ones(1, 1, 1, 1)

        self._c = torch.nn.ParameterList(
            [
                torch.nn.Parameter(
                    torch.tensor(
                        group.irrep(*j).endomorphism_basis(), dtype=torch.float32
                    )
                )
                for j in self.js
            ]
        )

        # for j in self.js:
        #     c = group.irrep(*j).endomorphism_basis()
        #     cg = group._clebsh_gordan_coeff(self.n, self.m, j)
        #     print(self.m, self.n, j)
        #     print(c, c.shape)
        #     print(cg, cg.shape)
        #     print()

        # print("stuff and things")
        # for i, j in enumerate(self.js):
        #     print(
        #         self.m,
        #         self.n,
        #         j,
        #         "\n",
        #         group._clebsh_gordan_coeff(self.n, self.m, j),
        #         "\n",
        #         self._c[i],
        #     )

        # print("\n")

        # for b, j in enumerate(self.js):
        #     coeff = _coeff[b]
        #     assert self._jJl[j] == coeff.shape[1]
        #     self.register_buffer(f"coeff_{b}", coeff)

        for b, j in enumerate(self.js):
            self.register_buffer(f"clebsch_gordan_{b}", _cg[b])

    def coeff(self, idx: int) -> torch.Tensor:
        # return getattr(self, f"coeff_{idx}")
        clebsch = getattr(self, f"clebsch_gordan_{idx}")
        return torch.einsum("mnsi,koi->ksmno", clebsch, self._c[idx])

    def sample_harmonics(
        self, points: Dict[Tuple, torch.Tensor], out: Dict[Tuple, torch.Tensor] = None
    ) -> Dict[Tuple, torch.Tensor]:
        if out is None:
            out = {
                j: torch.zeros(
                    (
                        points[j].shape[0],
                        self.dim_harmonic(j),
                        self.shape[0],
                        self.shape[1],
                    ),
                    device=points[j].device,
                    dtype=points[j].dtype,
                )
                for j in self.js
            }

        for j in self.js:
            if j in out:
                assert out[j].shape == (
                    points[j].shape[0],
                    self.dim_harmonic(j),
                    self.shape[0],
                    self.shape[1],
                ), (
                    out[j].shape,
                    points[j].shape[0],
                    self.dim_harmonic(j),
                    self.shape[0],
                    self.shape[1],
                )

        for b, j in enumerate(self.js):
            if j not in out:
                continue
            coeff = self.coeff(b)

            jJl = coeff.shape[1]

            Ys = points[j]

            out[j].view(
                (
                    Ys.shape[0],
                    1,  # self.group.irrep(*j).sum_of_squares_constituents,
                    jJl,
                    Ys.shape[1],
                    self.out_irrep.size,
                    self.in_irrep.size,
                )
            )[:] = torch.einsum(
                # 'Nnksm,miS->NnksiS',
                "kspnm,qim->qksipn",
                coeff,
                Ys,
            )
        return out

    def dim_harmonic(self, j: Tuple) -> int:
        if j in self._dim_harmonics:
            return self._dim_harmonics[j]
        else:
            return 0

    def attrs_j_iter(self, j: Tuple) -> Iterable:
        if self.dim_harmonic(j) == 0:
            return

        idx = self._start_index[j]

        j_attr = {"irrep:" + k: v for k, v in self.group.irrep(*j).attributes.items()}
        steerable_basis_j_attr = list(self.basis.steerable_attrs_j_iter(j))
        nr_c_mats = 1  # self.group.irrep(*j).sum_of_squares_constituents
        for k in range(nr_c_mats):
            for s in range(self._jJl[j]):
                for i, attr_i in enumerate(steerable_basis_j_attr):
                    attr = j_attr.copy()
                    attr.update(**attr_i)
                    attr["idx"] = idx
                    attr["j"] = j
                    attr["i"] = i
                    attr["s"] = s
                    attr["k"] = k
                    idx += 1

                    yield attr

    def attrs_j(self, j: Tuple, idx) -> Dict:
        assert 0 <= idx < self.dim_harmonic(j)

        full_idx = self._start_index[j] + idx

        dim = self.basis.multiplicity(j)

        attr = {"irrep:" + k: v for k, v in self.group.irrep(*j).attributes.items()}

        i = idx % dim
        attr_i = self.basis.steerable_attrs_j(j, i)

        attr.update(**attr_i)
        attr["idx"] = full_idx
        attr["j"] = j
        attr["i"] = i
        attr["s"] = (idx // dim) % self._jJl[j]
        attr["k"] = idx // (dim * self._jJl[j])

        return attr

    def __getitem__(self, idx):
        assert 0 <= idx < self.dim

        i = idx
        for j in self.js:
            dim = self.dim_harmonic(j)
            if i < dim:
                break
            else:
                i -= dim

        return self.attrs_j(j, i)

    def __iter__(self):
        for j in self.js:
            for attr in self.attrs_j_iter(j):
                yield attr
        # return chain(self.attrs_j_iter(j) for j in self.js)

    def __eq__(self, other):
        if not isinstance(other, LearnableWignerEckartBasis):
            return False
        elif (
            self.basis != other.basis
            or self.in_irrep != other.in_irrep
            or self.out_irrep != other.out_irrep
            or self.layer_id != other.layer_id
        ):
            # TODO check isomorphism too!
            return False
        elif len(self.js) != len(other.js):
            return False
        else:
            for b, (j, i) in enumerate(zip(self.js, other.js)):
                if j != i or not torch.allclose(self.coeff(b), other.coeff(b)):
                    return False
            return True

    def __hash__(self):
        return (
            hash(self.basis)
            + hash(self.in_irrep)
            + hash(self.out_irrep)
            + hash(tuple(self.js))
            + hash(self.layer_id)
        )

    _cached_instances = {}

    @classmethod
    def _generator(
        cls,
        basis: SteerableFiltersBasis,
        psi_in: Union[IrreducibleRepresentation, Tuple],
        psi_out: Union[IrreducibleRepresentation, Tuple],
        **kwargs,
    ) -> "IrrepBasis":
        assert len(kwargs) == 1
        assert "layer_id" in kwargs
        layer_id = kwargs["layer_id"]

        psi_in = basis.group.irrep(*basis.group.get_irrep_id(psi_in))
        psi_out = basis.group.irrep(*basis.group.get_irrep_id(psi_out))

        key = (basis, psi_in.id, psi_out.id, layer_id)

        if key not in cls._cached_instances:
            cls._cached_instances[key] = LearnableWignerEckartBasis(
                basis, in_irrep=psi_in, out_irrep=psi_out, layer_id=layer_id
            )
        return cls._cached_instances[key]


class LearnableWignerEckartBasisOLD(IrrepBasis):
    def __init__(
        self,
        basis: SteerableFiltersBasis,
        in_irrep: Union[str, IrreducibleRepresentation, int],
        out_irrep: Union[str, IrreducibleRepresentation, int],
        layer_id: int = None,
    ):
        r"""
        Solves the kernel constraint for a pair of input and output :math:`G`-irreps by using the Wigner-Eckart theorem
        described in Theorem 2.1 of
        `A Program to Build E(N)-Equivariant Steerable CNNs <https://openreview.net/forum?id=WE4qe9xlnQw>`_
        (see also
        `A Wigner-Eckart Theorem for Group Equivariant Convolution Kernels <https://arxiv.org/abs/2010.10952>`_
        ).
        The method relies on a :math:`G`-Steerable basis of scalar functions over the base space.
        Args:
            basis (SteerableFiltersBasis): a `G`-steerable basis for scalar functions over the base space
            in_repr (IrreducibleRepresentation): the input irrep
            out_repr (IrreducibleRepresentation): the output irrep
        """
        self.layer_id = layer_id
        group = basis.group

        in_irrep = group.irrep(*group.get_irrep_id(in_irrep))
        out_irrep = group.irrep(*group.get_irrep_id(out_irrep))

        assert in_irrep.group == group
        assert out_irrep.group == group
        assert in_irrep.group == out_irrep.group

        self.m = in_irrep.id
        self.n = out_irrep.id

        self._js_cg = group._tensor_product_irreps(self.m, self.n)

        self._js_cg = [(j, jJl) for j, jJl in self._js_cg if basis.multiplicity(j) > 0]

        _js = basis.js

        _js = [(j, jJl) for j, jJl in _js if basis.multiplicity(j) > 0]

        dim = 0
        self._dim_harmonics = {}
        self._jJl = {}
        for j, jJl in self._js_cg:
            self._dim_harmonics[j] = (
                basis.multiplicity(j)
                * jJl
                * 1  # group.irrep(*j).sum_of_squares_constituents
            )
            self._jJl[j] = jJl
            dim += self._dim_harmonics[j]

        super(LearnableWignerEckartBasis, self).__init__(
            basis, in_irrep, out_irrep, dim, harmonics=[_j for _j, _ in _js]
        )
        # SteerableFiltersBasis: a `G`-steerable basis for scalar functions over the base space
        self.basis = basis

        # _coeff = [
        #     torch.einsum(
        #         # 'mnsi,koi->mnkso',
        #         "mnsi,koi->ksmno",
        #         torch.tensor(
        #             group._clebsh_gordan_coeff(self.n, self.m, j), dtype=torch.float32
        #         ),
        #         torch.tensor(group.irrep(*j).endomorphism_basis(), dtype=torch.float32),
        #     )
        #     for j in self.js
        # ]

        _cg = [
            torch.tensor(
                group._clebsh_gordan_coeff(self.n, self.m, j), dtype=torch.float32
            )
            for j, _ in self._js_cg
        ]

        self._irrepmap = IrrepsMap._generator(self.layer_id, basis)
        self._c = dict()
        for _, (j, _) in enumerate(self._js_cg):
            for _, basis_j in enumerate(self.js):
                param = self._irrepmap(basis_j, j)
                self._c[f"equivariance layer {self.layer_id} {(basis_j, j)}"] = param

        self._c = torch.nn.ParameterDict(self._c)

        # for i, _ in enumerate(_cg):
        #     print(_cg[i], _cg[i].shape)
        #     # _cg[i] = torch.ones(1, 1, 1, 1)

        # self._c = torch.nn.ParameterList(
        #     [
        #         torch.nn.Parameter(
        #             torch.tensor(
        #                 group.irrep(*j).endomorphism_basis(), dtype=torch.float32
        #             )
        #         )
        #         for j in self.js
        #     ]
        # )

        # for j in self.js:
        #     c = group.irrep(*j).endomorphism_basis()
        #     cg = group._clebsh_gordan_coeff(self.n, self.m, j)
        #     print(self.m, self.n, j)
        #     print(c, c.shape)
        #     print(cg, cg.shape)
        #     print()

        # print("stuff and things")
        # for i, j in enumerate(self.js):
        #     print(
        #         self.m,
        #         self.n,
        #         j,
        #         "\n",
        #         group._clebsh_gordan_coeff(self.n, self.m, j),
        #         "\n",
        #         self._c[i],
        #     )

        # print("\n")

        # for b, j in enumerate(self.js):
        #     coeff = _coeff[b]
        #     assert self._jJl[j] == coeff.shape[1]
        #     self.register_buffer(f"coeff_{b}", coeff)

        for b, j in enumerate(self._js_cg):
            self.register_buffer(f"clebsch_gordan_{b}", _cg[b])

    def coeff(self, idx_basis: int, idx_cg_j: int) -> torch.Tensor:
        # return getattr(self, f"coeff_{idx}")
        clebsch = getattr(self, f"clebsch_gordan_{idx_cg_j}")
        basis_j, (j_cg, _) = self.js[idx_basis], self._js_cg[idx_cg_j]
        key = f"equivariance layer {self.layer_id} {(basis_j, j_cg)}"
        return torch.einsum("mnsi,koi->ksmno", clebsch, self._c[key])

        # return torch.einsum("mnsi,koi->ksmno", clebsch, self._irrepmap(j_basis, j_cg))

    def sample_harmonics(
        self, points: Dict[Tuple, torch.Tensor], out: Dict[Tuple, torch.Tensor] = None
    ) -> Dict[Tuple, torch.Tensor]:
        if out is None:
            out = {
                j: torch.zeros(
                    (
                        points[j].shape[0],
                        self.dim_harmonic(j),
                        self.shape[0],
                        self.shape[1],
                    ),
                    device=points[j].device,
                    dtype=points[j].dtype,
                )
                for j in self._js_cg
            }

        for j in self._js_cg:
            if j in out:
                assert out[j].shape == (
                    points[j].shape[0],
                    self.dim_harmonic(j),
                    self.shape[0],
                    self.shape[1],
                ), (
                    out[j].shape,
                    points[j].shape[0],
                    self.dim_harmonic(j),
                    self.shape[0],
                    self.shape[1],
                )
        for b_cg, (j_cg, _) in enumerate(self._js_cg):
            if j_cg not in out:
                continue
            for b_basis, j_basis in enumerate(self.js):
                coeff = self.coeff(b_basis, b_cg)

                jJl = coeff.shape[1]

                Ys = points[j_basis]

                out[j_cg].view(
                    (
                        Ys.shape[0],
                        1,  # self.group.irrep(*j).sum_of_squares_constituents,
                        jJl,
                        Ys.shape[1],
                        self.out_irrep.size,
                        self.in_irrep.size,
                    )
                )[:] += torch.einsum(
                    # 'Nnksm,miS->NnksiS',
                    "kspnm,qim->qksipn",
                    coeff,
                    Ys,
                )

        return out

    def dim_harmonic(self, j: Tuple) -> int:
        if j in self._dim_harmonics:
            return self._dim_harmonics[j]
        else:
            return 0

    def attrs_j_iter(self, j: Tuple) -> Iterable:
        if self.dim_harmonic(j) == 0:
            return

        idx = self._start_index[j]

        j_attr = {"irrep:" + k: v for k, v in self.group.irrep(*j).attributes.items()}
        steerable_basis_j_attr = list(self.basis.steerable_attrs_j_iter(j))
        nr_c_mats = 1  # self.group.irrep(*j).sum_of_squares_constituents
        for k in range(nr_c_mats):
            for s in range(self._jJl[j]):
                for i, attr_i in enumerate(steerable_basis_j_attr):
                    attr = j_attr.copy()
                    attr.update(**attr_i)
                    attr["idx"] = idx
                    attr["j"] = j
                    attr["i"] = i
                    attr["s"] = s
                    attr["k"] = k
                    idx += 1

                    yield attr

    def attrs_j(self, j: Tuple, idx) -> Dict:
        assert 0 <= idx < self.dim_harmonic(j)

        full_idx = self._start_index[j] + idx

        dim = self.basis.multiplicity(j)

        attr = {"irrep:" + k: v for k, v in self.group.irrep(*j).attributes.items()}

        i = idx % dim
        attr_i = self.basis.steerable_attrs_j(j, i)

        attr.update(**attr_i)
        attr["idx"] = full_idx
        attr["j"] = j
        attr["i"] = i
        attr["s"] = (idx // dim) % self._jJl[j]
        attr["k"] = idx // (dim * self._jJl[j])

        return attr

    def __getitem__(self, idx):
        assert 0 <= idx < self.dim

        i = idx
        for j in self.js:
            dim = self.dim_harmonic(j)
            if i < dim:
                break
            else:
                i -= dim

        return self.attrs_j(j, i)

    def __iter__(self):
        for j in self.js:
            for attr in self.attrs_j_iter(j):
                yield attr
        # return chain(self.attrs_j_iter(j) for j in self.js)

    def __eq__(self, other):
        if not isinstance(other, LearnableWignerEckartBasis):
            return False
        elif (
            self.basis != other.basis
            or self.in_irrep != other.in_irrep
            or self.out_irrep != other.out_irrep
            or self.layer_id != other.layer_id
        ):
            # TODO check isomorphism too!
            return False
        elif len(self.js) != len(other.js):
            return False
        else:
            for b, (j, i) in enumerate(zip(self.js, other.js)):
                if j != i or not torch.allclose(self.coeff(b), other.coeff(b)):
                    return False
            return True

    def __hash__(self):
        return (
            hash(self.basis)
            + hash(self.in_irrep)
            + hash(self.out_irrep)
            + hash(tuple(self.js))
            + hash(self.layer_id)
        )

    _cached_instances = {}

    @classmethod
    def _generator(
        cls,
        basis: SteerableFiltersBasis,
        psi_in: Union[IrreducibleRepresentation, Tuple],
        psi_out: Union[IrreducibleRepresentation, Tuple],
        **kwargs,
    ) -> "IrrepBasis":
        assert len(kwargs) == 1
        assert "layer_id" in kwargs
        layer_id = kwargs["layer_id"]
        psi_in = basis.group.irrep(*basis.group.get_irrep_id(psi_in))
        psi_out = basis.group.irrep(*basis.group.get_irrep_id(psi_out))

        key = (basis, psi_in.id, psi_out.id, layer_id)

        if key not in cls._cached_instances:
            cls._cached_instances[key] = LearnableWignerEckartBasis(
                basis, in_irrep=psi_in, out_irrep=psi_out, layer_id=layer_id
            )
        return cls._cached_instances[key]
