from escnn.kernels import SteerableKernelBasis, EmptyBasisException
from escnn.nn.modules.basismanager import BasisManager
from escnn.nn.modules.basismanager.basisexpansion_singleblock import normalize_basis

from typing import Callable, Dict, Iterable, Literal, Optional, Union, Tuple

import torch
import numpy as np

from .fused_basis import FusedLinearBasis, build_fused_basis, collect_irrepmaps
from .fused_directsum import FusedDirectSum, build_fused_direct_sum

__all__ = ["SingleBlockBasisSampler", "block_basissampler"]


def _wes():
    # imported lazily: wignereckart_solver imports this module
    from .kernels import wignereckart_solver
    return wignereckart_solver

# Fusing the constant part of the learnable basis (see escnn2/fused_basis.py) can be
# disabled for debugging / A-B measurement.
FUSE_LEARNABLE_BASIS = True

# When the basis-level map is over budget, fuse the coeff-level path across the
# irrep pairs of the direct sum (see escnn2/fused_directsum.py). Disable for A/B.
FUSE_DIRECT_SUM = True

# Assemble the sampled basis out of place (see `_sample_kernel_basis`) instead of with
# escnn's in-place writes into slices. Disable for A/B measurement.
OUT_OF_PLACE_ASSEMBLY = True


def _sample_from_harmonics(basis, harmonics):
    """``basis.sample`` from precomputed harmonics, via escnn's own (in-place)
    ``sample_harmonics``: the per-harmonic blocks concatenated in ``basis.js`` order."""
    outs = basis.sample_harmonics(harmonics)
    parts = [outs[j] for j in basis.js if basis.dim_harmonic(j) > 0]
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)


def _sample_kernel_basis(basis, points, harmonics=None):
    """Out-of-place equivalent of ``escnn.kernels.SteerableKernelBasis.sample``.

    escnn samples a direct-sum basis by letting every irrep-pair sub-basis write
    in place into a slice of one preallocated tensor per harmonic. That is fine
    for escnn, which samples once at construction, but here the basis is rebuilt
    with autograd every forward pass, and the backward of each in-place write into
    a view (``CopySlices``) clones the *whole* tensor: the cost grows as
    (#irrep pairs) x (basis size). For the 3D nets that was ~95% of a training
    step.

    The tensor being written is mostly zeros -- each irrep pair owns its own
    range of basis rows ``b_s:b_e`` (assigned contiguously, in pair order) and only
    its own ``(o, i)`` sub-block -- so the same result is obtained by sampling each
    pair into a fresh tensor, zero-padding it to the full ``(o, i)`` extent and
    concatenating along the basis axis: O(basis size) in both directions.

    Args:
        basis: an ``escnn.kernels.SteerableKernelBasis``
        points: ``(S, d)`` sampling points
        harmonics: optionally, ``basis.compute_harmonics(points)``, precomputed

    Returns:
        tensor of shape ``(S, basis.dim, basis.shape[0], basis.shape[1])``
    """
    S = points.shape[0]
    O, I = basis.shape
    Ys = basis.compute_harmonics(points) if harmonics is None else harmonics

    # Sample every irrep pair, collecting its blocks per harmonic. A field type
    # repeats irreps, and repeated irrep pairs share one sub-basis object (escnn
    # caches bases per irrep pair; escnn2 per irrep pair and layer_id), so each
    # distinct sub-basis is sampled once and its result reused: same points, same
    # parameters, same output.
    per_j = {j: [] for j in basis.js}
    memo = {}
    for ii in range(len(basis.in_sizes)):
        for oo in range(len(basis.out_sizes)):
            sub = basis.bases[ii][oo]
            if sub is None:
                continue
            slices = basis._slices[(ii, oo)]
            sampled = memo.get(id(sub))
            if sampled is None:
                sampled = memo[id(sub)] = sub.sample_harmonics(Ys)
            for j, (o_s, o_e, i_s, i_e, b_s, b_e) in slices.items():
                if b_e > b_s:
                    per_j[j].append((b_s, b_e, o_s, o_e, i_s, i_e, sampled[j]))

    parts = []
    for j in basis.js:
        dim_j = basis.dim_harmonic(j)
        if dim_j == 0:
            continue
        blocks = sorted(per_j[j], key=lambda t: t[0])
        rows, pos = [], 0
        for b_s, b_e, o_s, o_e, i_s, i_e, blk in blocks:
            assert b_s == pos, "irrep-pair basis rows are not contiguous"
            rows.append(torch.nn.functional.pad(blk, (i_s, I - i_e, o_s, O - o_e)))
            pos = b_e
        assert pos == dim_j
        sample_j = rows[0] if len(rows) == 1 else torch.cat(rows, dim=1)

        # change of basis, as in SteerableKernelBasis._change_of_basis
        if basis.A_inv is not None and basis.B is not None:
            sample_j = torch.einsum("no,pboi,ij->pbnj", basis.B.to(sample_j), sample_j, basis.A_inv.to(sample_j))
        elif basis.A_inv is not None:
            sample_j = torch.einsum("pboi,ij->pboj", sample_j, basis.A_inv.to(sample_j))
        elif basis.B is not None:
            sample_j = torch.einsum("no,pboi->pbni", basis.B.to(sample_j), sample_j)
        parts.append(sample_j)

    if not parts:
        return torch.zeros((S, 0, O, I), device=points.device, dtype=points.dtype)
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)


class SingleBlockBasisSampler(torch.nn.Module, BasisManager):
    def __init__(self, basis: SteerableKernelBasis, mask: np.ndarray = None):
        r"""

        Basis expansion method for a single contiguous block, i.e. for kernels whose input type and output type contain
        only fields of one type.

        Args:
            basis (SteerableKernelBasis): analytical basis to sample
            mask (np.ndarray, optional): binary mask to select only a subset of the basis elements.
                                         By default (``None``), all elements are kept.

        """

        super(SingleBlockBasisSampler, self).__init__()

        self.basis = basis

        if mask is None:
            mask = np.ones(len(basis), dtype=bool)

        assert mask.shape == (len(basis),) and mask.dtype == bool

        if not mask.any():
            raise EmptyBasisException

        self._mask = mask
        self._mask_all = bool(mask.all())
        self._mask_idx = torch.from_numpy(np.flatnonzero(mask))
        self.basis = basis

        # we need to know the real output size of the basis elements (i.e. without the change of basis and the padding)
        # to perform the normalization
        sizes = []
        for attr in basis:
            sizes.append(attr["shape"][0])

        sizes = torch.tensor(sizes, dtype=torch.float32).reshape(1, 1, 1, -1)

        # to normalize the basis
        self.register_buffer("sizes", sizes)

        # Lazily-built constant linear map from the learnable Fourier coefficients
        # to the sampled basis; see escnn2/fused_basis.py. `None` means "not built
        # yet", `False` means "not applicable / too large, use the slow path".
        self._fused: Union[None, Literal[False], FusedLinearBasis] = None
        self._irrepmaps = collect_irrepmaps(self.basis)
        # (points, harmonics sampled on them), see _sample_basis
        self._harmonics_cache: Optional[Tuple[torch.Tensor, Dict[Tuple, torch.Tensor]]] = None
        # Same None / False convention as _fused; see escnn2/fused_directsum.py.
        self._fused_ds: Union[None, Literal[False], FusedDirectSum] = None

    def _sample_reference(self, points: torch.Tensor) -> torch.Tensor:
        """The original sampling path: rebuild the basis from its small blocks."""
        return self._mask_and_normalise(self._sample_basis(points))

    def _mask_and_normalise(self, basis: torch.Tensor) -> torch.Tensor:
        """(k, p, o, i) sampled basis -> masked, normalised (p, o, i, k')."""
        norms = getattr(self, "norms", None)
        # basis has shape (p, k, o, i)
        # permute to (p, o, i, k)
        basis = basis.permute(1, 2, 3, 0)
        # Multiply with inverse norms if normalize() has been called.
        scale = norms if norms is not None else self.sizes.permute(3, 0, 1, 2)
        if self._mask_all:
            basis = basis * scale
        else:
            # Integer index, not the boolean mask: boolean indexing computes nonzero()
            # on the host, i.e. a device->host sync on every forward and backward.
            idx = self._mask_idx
            if idx.device != basis.device:
                idx = self._mask_idx = idx.to(basis.device)
            basis = basis.index_select(0, idx) * scale.index_select(0, idx)

        return basis.permute((3, 1, 2, 0))

    def _sample_basis(self, points: torch.Tensor) -> torch.Tensor:
        """``self.basis.sample(points)``, assembled out of place when possible.

        ``points`` may also be the harmonic probe key (see :meth:`set_harmonic_probe`),
        in which case the probe stands in for the sampled harmonics.
        """
        key = getattr(self, "_probe_key", None)
        probe = self._probe_harmonics() if key is not None and points is key else None
        assemble = (OUT_OF_PLACE_ASSEMBLY and isinstance(self.basis, SteerableKernelBasis)
                    and hasattr(self.basis, "_slices"))
        if probe is not None:
            if assemble:
                return _sample_kernel_basis(self.basis, points, probe)
            return _sample_from_harmonics(self.basis, probe)
        if not assemble:
            return self.basis.sample(points)
        # The harmonics depend only on the points, which are the layer's fixed grid.
        cached = self._harmonics_cache
        if cached is None or cached[0] is not points:
            with torch.no_grad():
                cached = (points, self.basis.compute_harmonics(points))
            self._harmonics_cache = cached
        return _sample_kernel_basis(self.basis, points, cached[1])

    # ------------------------------------------------------------------------------
    # Harmonic probe (point convolutions)
    #
    # For a point convolution the sampling points (the edge offsets) change every
    # forward pass, so nothing keyed on a fixed grid -- the fused maps, the harmonics
    # cache -- may be fed them. But everything after the harmonics is linear in them
    # (coefficients, padding, change of basis, mask, normalisation), so with an
    # identity "probe" in place of the sampled harmonics,
    #
    #     basis(P) = sum_h Y_h(P) * sample_probe()[h]      (Y: the harmonics at P)
    #
    # and the probe has a fixed identity, so the whole fusion stack applies to it
    # unchanged. See escnn2/pointconv.
    # ------------------------------------------------------------------------------

    def harmonic_channels(self) -> Iterable[Tuple[Tuple, int]]:
        """The (harmonic irrep j, ring index) channels any kept basis element uses."""
        channels = set()
        for i, attr in enumerate(self.basis):
            if self._mask[i]:
                channels.add((attr["j"], attr["radial_idx"]))
        return channels

    def set_harmonic_probe(self, channels, dims: Dict[Tuple, Tuple[int, int]], d: int):
        """Install the probe for the global channel list ``channels``.

        Args:
            channels: ordered list of ``(j, ring)``; channel ``c`` occupies the probe
                      rows ``offset_c : offset_c + dims[j][1]``.
            dims: ``j -> (number of rings, dim of j)``, as in ``compute_harmonics``.
            d: dimensionality of the base space.
        """
        n_rows = sum(dims[j][1] for j, _ in channels)
        js = [j for j in self.basis.js if j in dims]
        probes = {j: torch.zeros(n_rows, *dims[j]) for j in js}
        row = 0
        for j, r in channels:
            dim_j = dims[j][1]
            if j in probes:
                probes[j][row:row + dim_j, r, :] = torch.eye(dim_j)
            row += dim_j
        self._probe_js = js
        for k, j in enumerate(js):
            self.register_buffer(f"_probe_{k}", probes[j], persistent=False)
        # Stands in for the sampling points: provides the identity the fused maps are
        # validated against, plus shape and device. Moves with .to() like the probes;
        # a move rebuilds the fused maps once (they are built lazily per grid).
        self.register_buffer("_probe_key", torch.zeros(n_rows, d), persistent=False)
        self._invalidate_fused()

    def _probe_harmonics(self) -> Dict[Tuple, torch.Tensor]:
        return {j: getattr(self, f"_probe_{k}") for k, j in enumerate(self._probe_js)}

    def sample_probe(self) -> torch.Tensor:
        """The masked, normalised basis on the harmonic probe, ``(H', o, i, k)``."""
        key = getattr(self, "_probe_key", None)
        assert key is not None, "call set_harmonic_probe() first"
        return self.forward(key)

    def forward(self, points: torch.Tensor, dynamic: bool = False) -> torch.Tensor:
        """The masked, normalised basis sampled on ``points``, ``(p, o, i, k)``.

        Args:
            points: ``(p, d)`` sampling points
            dynamic: the points change from call to call (e.g. the edge offsets of a
                     point convolution): sample them directly, without building or
                     consulting any of the grid-keyed fused maps and caches, and with
                     gradients through the harmonics if ``points`` requires them.
        """
        # The basis is part of the likelihood path and is built in fp32 even under
        # torch.autocast (the convolution that consumes it still runs in half
        # precision). This also covers the lazy builds of the fused maps on the
        # first forward: measured under autocast, they would bake fp16/bf16 rounding
        # into constant maps used for the rest of training. See benchmarks/README.md,
        # "Precision and AMP".
        with torch.autocast(device_type=points.device.type, enabled=False):
            if dynamic:
                return self._sample_dynamic(points)
            return self._forward(points)

    def _sample_dynamic(self, points: torch.Tensor) -> torch.Tensor:
        if (OUT_OF_PLACE_ASSEMBLY and isinstance(self.basis, SteerableKernelBasis)
                and hasattr(self.basis, "_slices")):
            raw = _sample_kernel_basis(self.basis, points, self.basis.compute_harmonics(points))
        else:
            raw = self.basis.sample(points)
        return self._mask_and_normalise(raw)

    def _forward(self, points: torch.Tensor) -> torch.Tensor:
        assert len(points.shape) == 2

        if self._irrepmaps and FUSE_LEARNABLE_BASIS:
            fused = self._fused
            if fused is None or (fused is not False and not fused.valid_for(points)):
                fused = self._build_fused(points)
            if fused is not False:
                # Refresh the normalised Fourier coefficients exactly as the slow
                # path would -- this is the call that consumes the `fts_in` dirty
                # flag and sets `z` / `shift_loss` for the KL and alignment losses.
                for im in self._irrepmaps:
                    im.get_fourier_transforms([])
                # ... then replace the entire basis reconstruction with one GEMM.
                return fused([im.fts_out for im in self._irrepmaps])

        if self._irrepmaps:
            # No basis-level map (disabled, or over budget): fuse across the irrep
            # pairs of the direct sum instead.
            ds = self._direct_sum_fused(points)
            if ds is not None:
                im = self._irrepmaps[0]
                im.get_fourier_transforms([])
                return self._mask_and_normalise(ds(im.fts_out))

        return self._sample_reference(points)

    def _build_fused(self, points: torch.Tensor) -> Union[Literal[False], FusedLinearBasis]:
        fused = build_fused_basis(
            lambda: self._sample_reference(points), self._irrepmaps, points
        )
        self._fused = fused if fused is not None else False
        return self._fused

    def _direct_sum_fused(self, points: torch.Tensor) -> Optional[FusedDirectSum]:
        """The direct-sum-level fusion, built lazily; None if not applicable."""
        if not (FUSE_DIRECT_SUM and OUT_OF_PLACE_ASSEMBLY and _wes().FUSE_COEFF):
            return None
        ds = self._fused_ds
        if ds is False:
            return None
        if ds is not None and ds.valid_for(points):
            return ds
        ds = None
        if (len(self._irrepmaps) == 1 and isinstance(self.basis, SteerableKernelBasis)
                and hasattr(self.basis, "_slices")):
            key = getattr(self, "_probe_key", None)
            if key is not None and points is key:
                # point convolutions: the harmonic probe stands in for the harmonics
                harmonics = self._probe_harmonics()
            else:
                self._sample_basis(points)  # populates the harmonics cache for `points`
                assert self._harmonics_cache is not None
                harmonics = self._harmonics_cache[1]
            ds = build_fused_direct_sum(
                self.basis, points, harmonics,
                lambda: _sample_kernel_basis(self.basis, points, harmonics),
                self._irrepmaps[0],
            )
        self._fused_ds = ds if ds is not None else False
        return ds

    def _invalidate_fused(self):
        self._fused = None
        self._fused_ds = None

    def get_element_info(self, id: int) -> Dict:
        idx = 0
        for i, attr in enumerate(self.basis):
            if self._mask[i]:
                if idx == id:
                    attr["id"] = idx
                    return attr
                else:
                    idx += 1

    def get_basis_info(self) -> Iterable[Dict]:
        idx = 0
        for i, attr in enumerate(self.basis):
            if self._mask[i]:
                attr["id"] = idx
                idx += 1
                yield attr

    def dimension(self) -> int:
        return self._mask.astype(int).sum()

    def normalize(self, points: torch.Tensor):
        """
        Compute the norms of the basis sampled with points and store as buffer.
        """
        with torch.no_grad():
            sampled_basis = self.basis.sample(points).permute(1, 2, 3, 0)

        b = sampled_basis.shape[0]

        norms = torch.einsum(
            "bop...,bpq...->boq...", (sampled_basis, sampled_basis.transpose(1, 2))
        ).detach()

        norms = torch.einsum("bii...->b", norms)
        norms /= self.sizes.flatten()
        norms[norms < 1e-15] = 0
        norms = torch.sqrt(norms)

        norms[norms < 1e-6] = 1
        norms[norms != norms] = 1

        mask = norms**2 < 1e-2

        norms = 1 / norms

        norms[mask] = 0

        norms = norms.view(b, *([1] * (len(sampled_basis.shape) - 1)))

        self.register_buffer("norms", norms)

        # The fused map folds `norms` in as a constant, so it is stale now.
        self._invalidate_fused()

    def __eq__(self, other):
        if isinstance(other, SingleBlockBasisSampler):
            return self.basis == other.basis and np.all(self._mask == other._mask)
        else:
            return False

    def __hash__(self):
        return 10000 * hash(self.basis) + hash(self._mask.tobytes())


# dictionary storing references to already built basis samplers
# when a new filter tensor is built, it is also stored here
# when the same basis is built again (eg. in another layer), the already existing filter tensor is retrieved
_stored_filters = {}


def block_basissampler(
    basis: SteerableKernelBasis,
    basis_filter: Optional[Callable[[dict], bool]] = None,
    recompute: bool = False,
) -> SingleBlockBasisSampler:
    r"""


    Args:
        basis (SteerableKernelBasis): basis defining the space of kernels
        basis_filter (callable, optional): filter for the basis elements. Should take a dictionary containing an
                                           element's attributes and return whether to keep it or not.
        recompute (bool, optional): whether to recompute new bases or reuse, if possible, already built tensors.

    """

    if basis_filter is not None:
        mask = np.zeros(len(basis), dtype=bool)
        for b, attr in enumerate(basis):
            mask[b] = basis_filter(attr)
    else:
        mask = np.ones(len(basis), dtype=bool)

    if not recompute:
        # compute the mask of the sampled basis containing only the elements allowed by the filter
        key = (basis, mask.tobytes())
        if key not in _stored_filters:
            _stored_filters[key] = SingleBlockBasisSampler(basis, mask)

        return _stored_filters[key]

    else:
        return SingleBlockBasisSampler(basis, mask)
