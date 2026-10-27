from collections import defaultdict
from functools import partial
from typing import Any, Dict, Iterable, List, Tuple, Union, Optional

import numpy as np
import torch
from escnn import gspaces
from escnn.group import *
from escnn.kernels.steerable_filters_basis import SteerableFiltersBasis
from torch.nn.functional import normalize

from . import fouriernonliniearity as _fnl
from .fouriernonliniearity import (FTSoftmaxNormalisation, InvFourier, QuadratureNormalisation, normalise_batched,
                                   sampling_matrix_so3, vallee_poussin_scales)
from escnn.group import o2_group, so2_group
import time
import warnings


# Irrepmaps whose normalised Fourier coefficients must be recomputed: set by the
# backward hook on ``fts_in`` (see set_grad_flag), cleared by a refresh.
_RECOMPUTE_FT: Dict["IrrepsMapFourierBLact", bool] = {}
# Irrep maps whose fts_out is temporarily replaced by an injected vector (escnn2.tied_breaking):
# _needs_refresh must not recompute (overwrite) it. Holds instances only while an injection is active.
_NO_REFRESH: set = set()


# Helper function to keep track of irrepmaps that have undergone backprop.
def set_grad_flag(irrepsmap, _):
    _RECOMPUTE_FT[irrepsmap] = True
    # a cached SUBGROUP projector holds this step's autograd graph: never reuse it after a backward
    if "parametrizations" in irrepsmap._modules:
        for p in irrepsmap.parametrizations.fts_in:
            if hasattr(p, "_cache"):
                p._cache.clear()


# The same dict, under the name existing code uses.
set_grad_flag.recompute_ft = _RECOMPUTE_FT  # type: ignore[attr-defined]


# How IrrepsMapFourierBLact.kl_divergence estimates the KL divergence:
#
#   "auto" (default)  "quadrature" where the normalisation grid is not an exact
#                     quadrature rule for the likelihood's band (SO(3), O(3): Thomson
#                     grids), "legacy" where it is (SO(2), O(2), finite groups --
#                     there the legacy estimate is the exact KL on that grid, so
#                     results are unchanged).
#   "legacy"          the original estimator for every group: reproduces runs made
#                     before this option existed. For SO(3)/O(3) it is biased: it
#                     depends on the (otherwise irrelevant) constant logit offset
#                     fts_in[0], which the optimiser then drifts without bound, and
#                     it goes negative for peaked likelihoods. See
#                     benchmarks/README.md, section 11.
#   "quadrature"      the fine-grid estimator for every group.
#
# The quadrature estimator is KL(p || q) = sum_g p_g log(p_g / q_g) over a fixed set
# of KL_QUADRATURE_POINTS Haar-distributed group elements (seeded, shared by all
# layers with the same group and bandlimit), with p_g, q_g the softmax of the logits
# A_kl @ fts_in: a discrete KL, so non-negative, and independent of the logits'
# constant offset, converging to the continuous KL as the number of points grows.
KL_ESTIMATOR = "auto"
KL_QUADRATURE_POINTS = 16384

# How a learnt likelihood on SO(3)/O(3) is normalised (read when an irrepmap is
# constructed; other groups always use "grid"). See benchmarks/README.md section 13.
#   "grid"        the original: softmax on a Thomson grid of ~2·dim points, least-squares
#                 fit at L_out. For peaked likelihoods the fit aliases (mass < 1) and the
#                 truncation at L_out rings negative.
#   "quadrature"  softmax on the KL_QUADRATURE_POINTS fixed Haar points, least-squares
#                 projection there (almost exact), mass rescaled to exactly 1.
#   "smoothed"    "quadrature" convolved with a de la Vallee Poussin kernel of degree
#                 L_out: non-negative, mass 1, exactly band-limited at L_out.
#   "square"      lambda = f^2 / E[f^2] with f band-limited at L (fts_in are f's
#                 coefficients): no softmax; exact when L_out >= 2 L.
#   "sos"         sum of squares f^2 + sum_k g_k^2 (SOS_COMPONENTS functions in total).
# "quadrature", "square" and "sos" also apply to SO(2)/O(2); "smoothed" is SO(3)/O(3) only.
LIKELIHOOD = "grid"
SOS_COMPONENTS = 3

# Restrict every learnt likelihood to be invariant under a subgroup K of its group, so a
# layer can break the symmetry only down to K (read when an irrepmap is constructed):
#   None                   unrestricted (default)
#   (sg_id, axis)          sg_id an escnn subgroup id of the group (e.g. for O(3):
#                          (False, False, -1) = SO(2) about z, ('cone', -1) = O(2) with
#                          the mirrors containing z, (True, True, -1) = O(2) x C2, the
#                          symmetry of an undirected z axis). The second entry is the axis:
#                          "z" (as given), or (SO(3)/O(3)) K conjugated by a learnt rotation R,
#                          K_R = R K R^-1, initialised at random: "learn" (one R per irrep map)
#                          or "shared" (one R for the whole network). False / True mean "z" /
#                          "learn".
# A layer is exactly h-equivariant iff lambda(h^-1 g) = lambda(g) for all g (the kernel is
# the lambda-average of g . k0; checked on the layers, benchmarks/test_subgroup.py). With
# lambda = A f the translate is f -> rho(h) f (rho the spectral regular representation the
# coefficients live in), so K-invariance is f in the rho|_K-invariant subspace. fts_in is
# parametrised through the orthogonal projector onto it (torch.nn.utils.parametrize: every
# use of fts_in sees the projected value) and fts_out is projected after the normalisation.
# (Before the Fourier-convention fix below the layers used lambda(g^-1), up to scaling, so
# this was right-invariance of lambda.) See benchmarks/README.md section 16.
SUBGROUP: Optional[Tuple[Any, Union[str, bool]]] = None
# Constrain only the first N layers to SUBGROUP (later layers are free), e.g. when the task has the
# symmetry only locally: early layers see parts, late layers combine them. The layer index is
# layer_id % 100 % 10, which matches the networks' id schemes (point networks: layer + 100 *
# iteration; networks_cnn: channel * 10 + layer + 100 * iteration). None: every layer.
SUBGROUP_LAYERS: Optional[int] = None


def subgroup_applies(layer_id: int) -> bool:
    """Is ``SUBGROUP`` applied to the irrep map of layer ``layer_id`` (``SUBGROUP_LAYERS``)?"""
    return SUBGROUP is not None and (SUBGROUP_LAYERS is None or int(layer_id) % 100 % 10 < SUBGROUP_LAYERS)

# Constrain every learnt likelihood to be a positive-definite function (read when an irrepmap
# is constructed; class PSDProjection). The Fourier blocks int f psi of the logits ("grid",
# "quadrature", "smoothed": every nontrivial irrep, the constant stays free) or of f ("square":
# every irrep) are kept symmetric positive semidefinite. Then (Bochner) f is positive definite:
# its maximum is at the identity, f(g^-1) = f(g), and by Krein's inequality
# |f(h^-1 g) - f(g)|^2 <= 2 f(e) (f(e) - f(h)), so a value near the peak at h means the layer
# is nearly h-equivariant. exp and squares of positive-definite functions are positive
# definite, so lambda is too: exactly for "square", up to the grid fit's error for the softmax
# normalisations. This fixes exactly the gauge the alignment loss fixes softly (where the mode
# sits). Enforced by projection (projected gradient descent): fts_in stays a free parameter and
# is projected onto the cone (symmetric part, negative eigenvalues clipped) whenever the map
# refreshes, i.e. once after every update, before it is used. A factorisation B B^T does not
# work: at the uniform start B = 0 is a saddle, blocks that shrink once never regrow under Adam,
# and the likelihoods stayed almost uniform (benchmarks/README.md section 18). Uniform lambda
# (all nontrivial blocks 0) is in the cone, so training starts exactly equivariant. Not with
# "sos" or SUBGROUP.
POSITIVE_DEFINITE = False


def _invariant_projector(rho: Representation, sg_id) -> np.ndarray:
    """Orthogonal projector onto the vectors fixed by ``rho`` restricted to subgroup ``sg_id``."""
    res = rho.restrict(sg_id)
    trivial = res.group.trivial_representation.id
    Q = res.change_of_basis
    cols, pos = [], 0
    for irr in res.irreps:
        d = res.group.irrep(*irr).size
        if irr == trivial:
            cols.append(pos)
        pos += d
    Qt = Q[:, cols]
    return Qt @ Qt.T


def _rotation_generators(G: Group, rho: Representation, t: float = 0.1) -> np.ndarray:
    """``(3, n, n)`` generators J_k with rho(exp(v)) = expm(sum_k v_k J_k) for rotations
    (rotation vector v), from a matrix logarithm at a small angle (as sampling_matrix_so3)."""
    from scipy.linalg import logm
    J = []
    for k in range(3):
        v = np.zeros(3)
        v[k] = t
        g = G.element((0, v), param="EV") if isinstance(G, O3) else G.element(v, param="EV")
        J.append(np.real(logm(rho(g))) / t)
    return np.stack(J)


# The likelihood the layers use (2026-10-21 fix). lambda(g) = A(g) f is defined by the
# sampling matrix A of escnn's Fourier convention (fouriernonliniearity._build_kernel,
# copied from escnn's FourierPointwise): lambda(g) = sum_psi sqrt(d_psi) tr(F_psi psi(g)),
# i.e. F_psi = sqrt(d_psi) int lambda(g) psi(g)^T dg. The Wigner-Eckart solution of the
# lambda-averaged kernel needs lambda_hat(psi) = int lambda(g) psi(g) dg. Until the fix the
# blocks F_psi were handed over as they are, so the layers used
#     lambda_layer(g) = sum_psi sqrt(d_psi) [psi-part of lambda](g^-1)
# (SO(2): sqrt(2) lambda(g), no inversion): the argument inverted and every non-trivial
# component scaled by sqrt(d), about twice as peaked as the normalised, regularised and
# analysed lambda, and not non-negative even for LIKELIHOOD="square". Now the solver gets
# int lambda(g) psi(g) dg exactly (_fourier_block_maps), so the layers use lambda itself
# and are h-equivariant iff lambda(h^-1 g) = lambda(g). See benchmarks/README.md section 15.
_BLOCK_MAP_CACHE: Dict[Any, Dict] = {}


def _fourier_block_maps(group: Group, irreps: List) -> Dict:
    """``{psi.id: W_psi}``, ``W_psi`` of shape ``(d*d, n_psi)``: for lambda = A f (A the
    sampling matrix of ``irreps``), vec(int lambda(g) psi(g) dg) = W_psi f_psi, with f_psi
    the coefficients of psi (row-major vec). Exact: the psi-part of lambda is K vec(psi(g))
    for a constant K (least squares on random elements; the relation is exact), and
    int vec(psi) vec(psi)^T dg is the projector onto the commutant of psi."""
    key = (str(group), tuple(irreps))
    if key in _BLOCK_MAP_CACHE:
        return _BLOCK_MAP_CACHE[key]
    psis = [group.irrep(*i) for i in irreps]
    n = 3 * max(p.size for p in psis) ** 2 + 20
    if isinstance(group, (SO3, O3)):
        from scipy.spatial.transform import Rotation
        rv = Rotation.random(n, random_state=0).as_rotvec()
        fl = np.random.default_rng(0).integers(0, 2, n) if isinstance(group, O3) else None
        A = sampling_matrix_so3(group, irreps, rv, fl)
        elems = [group.element((int(f), v), param="EV") if fl is not None else group.element(v, param="EV")
                 for f, v in zip(fl if fl is not None else [0] * n, rv)]
    else:
        state = np.random.get_state()
        np.random.seed(0)
        try:
            elems = [group.sample() for _ in range(n)]
        finally:
            np.random.set_state(state)
        A = InvFourier(gspaces.no_base_space(group), channels=1, irreps=irreps, grid=elems).A.double().numpy()
    out, pos = {}, 0
    for psi in psis:
        d = psi.size
        n_psi = d * d // psi.sum_of_squares_constituents
        V = np.stack([psi(g).reshape(-1) for g in elems])                 # (n, d*d)
        Kt, *_ = np.linalg.lstsq(V, A[:, pos:pos + n_psi], rcond=None)    # (d*d, n_psi)
        err = np.abs(V @ Kt - A[:, pos:pos + n_psi]).max()
        assert err < 1e-6, f"likelihood not linear in psi{psi.id}: residual {err:.1e}"
        E = psi.endomorphism_basis().reshape(psi.sum_of_squares_constituents, -1)
        U, _ = np.linalg.qr(E.T)                                          # orthonormal commutant basis
        Proj = (U @ U.T).reshape(d, d, d, d)                              # int psi(g) (x) psi(g) dg
        P = Proj.transpose(0, 2, 1, 3).reshape(d * d, d * d)              # int vec(psi) vec(psi)^T dg
        out[psi.id] = P @ Kt
        pos += n_psi
    _BLOCK_MAP_CACHE[key] = out
    return out


def translation_matrices(group: Group, irreps: List, elements: List[GroupElement]) -> np.ndarray:
    """``(len(elements), n, n)`` matrices rho(h) with lambda(h^-1 g) = A(g) rho(h) f for lambda = A f:
    the translates whose overlap with lambda is the degree of h-equivariance of the layer."""
    rho = group.spectral_regular_representation(*irreps)
    return np.stack([rho(h) for h in elements])


def legacy_layer_coefficients(group: Group, irreps: List, fts_out: torch.Tensor) -> torch.Tensor:
    """For a run made before the Fourier-convention fix (see _fourier_block_maps): the
    coefficients, in the current convention (lambda = A f), of the likelihood its layers
    actually used, lambda_layer. The old code handed the solver the blocks
    einsum(endomorphism basis, f_psi) where int lambda(g) psi(g) dg belongs; lambda_layer is the
    function with those Fourier blocks: f' = W^+ vec(old block)."""
    maps = _fourier_block_maps(group, irreps)
    out, pos = [], 0
    f = fts_out.detach().double().cpu()
    for irr in irreps:
        psi = group.irrep(*irr)
        d, s_ = psi.size, psi.sum_of_squares_constituents
        n_psi = d * d // s_
        E = torch.from_numpy(psi.endomorphism_basis()).double()
        old = torch.einsum("knm, ml -> nkl", E, f[pos:pos + n_psi].view(d, d // s_)).reshape(-1)
        W = torch.from_numpy(maps[psi.id])
        out.append(torch.linalg.lstsq(W, old[:, None]).solution[:, 0])
        pos += n_psi
    return torch.cat(out)


# Initial direction (unit 3-vector) of every learnt SUBGROUP axis, e.g. the training data's
# distinguished principal axis (experiments/util.py::data_axis, CLI --eq_axis_init data); None:
# random (seeded). Read when a LearntAxis is constructed.
AXIS_INIT: Optional[np.ndarray] = None


class LearntAxis(torch.nn.Module):
    """The learnt rotation R (rotation vector ``axis_rotation``) that moves a SUBGROUP's z axis:
    K_R = R K R^-1. Initialised at random (seeded), or as the smallest rotation taking z to
    ``AXIS_INIT``. One per irrep map ("learn"), or one per network shared by all its maps
    ("shared", see ``SubgroupProjection``)."""

    def __init__(self, seed: int = 0):
        super().__init__()
        from scipy.spatial.transform import Rotation
        if AXIS_INIT is not None:
            rv = Rotation.align_vectors([np.asarray(AXIS_INIT, float)], [[0.0, 0.0, 1.0]])[0].as_rotvec()
        else:
            rv = Rotation.random(random_state=int(seed or 0) % 2**31).as_rotvec()
        self.axis_rotation = torch.nn.Parameter(torch.as_tensor(rv, dtype=torch.get_default_dtype()))


# LearntAxis instances for SUBGROUP axis "shared", keyed (group, layer_id // 100): the networks
# offset their layer ids by 100 per model built in a process (id_generator), so this is one axis
# per network, as the layer-id caches give one likelihood per layer.
_SHARED_AXES: Dict[Any, LearntAxis] = {}


class PSDProjection(torch.nn.Module):
    """Projection of an irrep map's ``fts_in`` onto the coefficients of positive-definite
    functions (``POSITIVE_DEFINITE``): per irrep psi of ``irreps`` the block M = int f psi (the
    exact block map of ``_fourier_block_maps``) is replaced by the nearest (Frobenius) symmetric
    PSD matrix and mapped back by the block map's pseudo-inverse (for an irrep of complex type
    that keeps the commuting part, a I with a >= 0). ``skip_trivial``: leave the trivial
    coefficient free (a softmax ignores the constant)."""

    def __init__(self, group: Group, irreps: List, skip_trivial: bool):
        super().__init__()
        W = _fourier_block_maps(group, irreps)
        dtype = torch.get_default_dtype()
        self.skip_trivial = skip_trivial
        self.sizes: List[int] = []
        self.trivial: List[bool] = []
        for i, irr in enumerate(irreps):
            psi = group.irrep(*irr)
            self.register_buffer(f"W_{i}", torch.as_tensor(W[psi.id], dtype=dtype))
            self.register_buffer(f"Winv_{i}", torch.as_tensor(np.linalg.pinv(W[psi.id]), dtype=dtype))
            self.sizes.append(psi.size)
            self.trivial.append(psi.is_trivial())

    @torch.no_grad()
    def project(self, fts: torch.Tensor) -> torch.Tensor:
        # On the CPU in float64 with autocast off: the blocks are tiny (d <= 2 L + 1), and the CUDA
        # eigensolver returned NaN for the all-zero blocks of a uniform likelihood under bf16 training.
        with torch.autocast(device_type=fts.device.type, enabled=False):
            c_all = fts.detach().to("cpu", torch.float64)
            out, pos = [], 0
            for i, (d, triv) in enumerate(zip(self.sizes, self.trivial)):
                W = getattr(self, f"W_{i}").to("cpu", torch.float64)
                n = W.shape[1]
                c = c_all[pos:pos + n]
                pos += n
                if (triv and self.skip_trivial) or not bool(c.abs().max() > 0):
                    out.append(c)
                    continue
                M = (W @ c).view(d, d)
                ev, V = torch.linalg.eigh((M + M.T) / 2)
                M = (V * ev.clamp(min=0)) @ V.T
                out.append(getattr(self, f"Winv_{i}").to("cpu", torch.float64) @ M.reshape(-1))
            return torch.cat(out).to(fts.device, fts.dtype)


class SubgroupProjection(torch.nn.Module):
    """Parametrisation of an irrep map's ``fts_in`` onto the likelihoods invariant under a
    subgroup K (see ``SUBGROUP``); :meth:`project_out` does the same for ``fts_out``.
    ``axis``: "z" (K as given), "learn" (K_R with a learnt R per irrep map) or "shared" (one
    learnt R for every irrep map of the network)."""

    def __init__(self, group: Group, in_irreps: List, out_irreps: List, sg_id, axis: Union[str, bool] = "z",
                 seed: int = 0):
        super().__init__()
        axis = {False: "z", True: "learn"}.get(axis, axis)
        assert axis in ("z", "learn", "shared"), axis
        self.sg_id = sg_id
        self.axis_mode = axis
        self.learn_axis = axis != "z"
        dtype = torch.get_default_dtype()
        rhos = [group.spectral_regular_representation(*irr) for irr in (in_irreps, out_irreps)]
        for name, rho in zip(("in", "out"), rhos):
            self.register_buffer(f"P_{name}", torch.as_tensor(_invariant_projector(rho, sg_id), dtype=dtype))
        if self.learn_axis:
            assert isinstance(group, (SO3, O3)), "a learnt axis needs SO(3) or O(3)"
            for name, rho in zip(("in", "out"), rhos):
                self.register_buffer(f"J_{name}", torch.as_tensor(_rotation_generators(group, rho), dtype=dtype))
            if axis == "shared":
                key = (str(group), int(seed or 0) // 100)
                if key not in _SHARED_AXES:
                    _SHARED_AXES[key] = LearntAxis(seed=key[1])
                self.learnt_axis = _SHARED_AXES[key]
            else:
                self.learnt_axis = LearntAxis(seed=seed)
        self._cache: Dict[str, Tuple[Any, torch.Tensor]] = {}

    @property
    def axis_rotation(self) -> torch.nn.Parameter:
        return self.learnt_axis.axis_rotation

    def projector(self, which: str = "in") -> torch.Tensor:
        """Projector onto the coefficients of K-invariant likelihoods (with a learnt axis,
        K_R = R K R^-1: rho(R) P rho(R)^T, computed once per value of the axis parameter)."""
        P = getattr(self, f"P_{which}")
        if not self.learn_axis:
            return P
        w = self.axis_rotation
        key = (w._version, w.device, torch.is_grad_enabled())
        hit = self._cache.get(which)
        if hit is not None and hit[0] == key:
            return hit[1]
        J = getattr(self, f"J_{which}")
        # full precision under autocast: part of the likelihood path (benchmarks/README.md section 7)
        with torch.autocast(device_type=P.device.type, enabled=False):
            R = torch.linalg.matrix_exp(torch.einsum("k,kij->ij", w.to(J.dtype), J))
            out = R @ P @ R.T
        self._cache[which] = (key, out)
        return out

    def axis(self) -> np.ndarray:
        """The image of the z axis under the learnt rotation (z without a learnt axis)."""
        if not self.learn_axis:
            return np.array([0.0, 0.0, 1.0])
        from scipy.spatial.transform import Rotation
        return Rotation.from_rotvec(self.axis_rotation.detach().cpu().double().numpy()).apply([0.0, 0.0, 1.0])

    def forward(self, fts_in: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=fts_in.device.type, enabled=False):
            return self.projector("in").to(fts_in.dtype) @ fts_in

    def project_out(self, fts_out: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=fts_out.device.type, enabled=False):
            return self.projector("out").to(fts_out.dtype) @ fts_out


_KL_GRID_CACHE: Dict[Any, torch.Tensor] = {}


def _kl_sampling_matrix(group, irreps, n_points: int, seed: int = 0) -> torch.Tensor:
    """Rows ``rho(g) @ kernel`` (the logits' basis functions) at ``n_points``
    Haar-distributed elements of ``group``, drawn with a fixed seed. Shared by every
    irrepmap with the same group and band."""
    key = (str(group), tuple(irreps), n_points, seed)
    if key not in _KL_GRID_CACHE:
        rng = np.random.default_rng(seed)
        if isinstance(group, (SO3, O3)):
            from scipy.spatial.transform import Rotation
            rotvecs = Rotation.random(n_points, random_state=seed).as_rotvec()
            flips = rng.integers(0, 2, n_points) if isinstance(group, O3) else None
            elems = [group.element((int(f), v), param="EV") if flips is not None
                     else group.element(v, param="EV")
                     for f, v in zip(flips if flips is not None else [0] * n_points, rotvecs)]
            A = sampling_matrix_so3(group, irreps, rotvecs, flips, check=elems)
        else:
            state = np.random.get_state()
            np.random.seed(seed)
            try:
                elems = [group.sample() for _ in range(n_points)]
            finally:
                np.random.set_state(state)
            act = gspaces.no_base_space(group)
            A = InvFourier(act, channels=1, irreps=irreps, grid=elems).A.numpy()
        _KL_GRID_CACHE[key] = torch.as_tensor(A, dtype=torch.get_default_dtype())
    return _KL_GRID_CACHE[key]


# InvFourier samplers used by get_distribution, shared by every irrepmap with the
# same group, output bandlimit and grid. They hold only the constant matrix A, but
# building one evaluates the representation at every grid element in Python --
# ~23 s each for the 3D sphere grid, previously paid once per layer per run.
_INV_FOURIER_CACHE = {}


def _shared_inv_fourier(key, build):
    if key not in _INV_FOURIER_CACHE:
        _INV_FOURIER_CACHE[key] = build()
    return _INV_FOURIER_CACHE[key]


def _grids_3d(group, n, n_theta, sphere=True, axes=True):
    """The two SO(3)/O(3) grids of ``get_distribution`` -- the sphere grid of
    rotation vectors (identities first) and the per-axis grid -- each as
    ``(elements, rotation vectors (N, 3), reflection flags (N,) or None)``; a grid
    not asked for (``sphere`` / ``axes`` False) is returned as None.

    The elements are created exactly as before (the plotting code uses them); the
    rotation vectors are recorded alongside, so the sampling matrix needs no
    ``element.to("EV")`` round trip (slow, and ill-conditioned at angle ~pi).
    A single-axis "XYZ" Euler rotation by ``a`` is the rotation vector ``a * e_k``.
    """
    is_o3 = isinstance(group, O3)
    # Ensure that pi exists.
    angles = torch.cat(
        [torch.linspace(0, np.pi, n // 2), torch.linspace(np.pi, 2 * np.pi, n // 2)]
    )
    # Generate grid over 3D unit vectors on the sphere: azimuthal and polar angles.
    phi = angles.clone()
    gamma = torch.cat(
        [torch.linspace(0, 0.5 * np.pi, n // 2), torch.linspace(0.5 * np.pi, np.pi, n // 2)]
    )
    gamma, phi = torch.meshgrid(phi, gamma, indexing="ij")
    x = torch.sin(gamma) * torch.cos(phi)
    y = torch.sin(gamma) * torch.sin(phi)
    z = torch.cos(gamma)
    vectors = torch.stack([x.flatten(), y.flatten(), z.flatten()], dim=1)

    sphere_grid = axes_grid = None
    zero = np.zeros(3)
    elems, rvs, flips = [group.identity], [zero], [0]
    if not sphere:
        pass
    elif not is_o3:
        # Euler vectors using various rotations theta.
        for theta in torch.linspace(np.pi / n_theta, np.pi, n_theta):
            for vector in vectors:
                v = theta * vector
                elems.append(group.element(v, param="EV"))
                rvs.append(v.numpy())
                flips.append(0)
    else:
        # Reflection without rotation, then rotations over Euler vectors for both
        # the non-reflective and the reflective domain.
        elems.append(group.element((1, np.array([0, 0, 0])), param="EV"))
        rvs.append(zero)
        flips.append(1)
        for reflect in (0, 1):
            for theta in np.linspace(np.pi / 4, np.pi, n_theta):
                for vector in vectors:
                    v = theta * vector
                    elems.append(group.element((reflect, v), param="EV"))
                    rvs.append(np.asarray(v, dtype=np.float64))
                    flips.append(reflect)
    if sphere:
        sphere_grid = (elems, np.stack(rvs).astype(np.float64), np.array(flips) if is_o3 else None)

    # n angles over each rotation axis (for both domains in O(3)).
    elems, rvs, flips = [], [], []
    for reflect in ((0, 1) if is_o3 else (0,)) if axes else ():
        for k in range(3):
            for angle in angles:
                xyz: List[Any] = [0, 0, 0]
                xyz[k] = angle
                elems.append(group.element((reflect, tuple(xyz)) if is_o3 else tuple(xyz), param="XYZ"))
                rv = np.zeros(3)
                rv[k] = float(angle)
                rvs.append(rv)
                flips.append(reflect)
    if axes:
        axes_grid = (elems, np.stack(rvs), np.array(flips) if is_o3 else None)
    return sphere_grid, axes_grid


def _sphere_grid_3d(group, n, n_theta):
    sphere, _ = _grids_3d(group, n, n_theta, axes=False)
    assert sphere is not None
    return sphere


def _axes_grid_3d(group, n, n_theta):
    _, axes = _grids_3d(group, n, n_theta, sphere=False)
    assert axes is not None
    return axes


def _inv_fourier_3d(act, irreps, grid, rotvecs, flips, **kwargs):
    """InvFourier over an SO(3)/O(3) grid, with its sampling matrix built in one
    batched step (``sampling_matrix_so3``, ~1 s for 40k elements instead of ~45 s).
    Falls back to escnn's element-by-element construction if that is not applicable
    or does not reproduce it."""
    G = act.fibergroup
    try:
        A = sampling_matrix_so3(G, irreps, rotvecs, flips, check=grid)
    except Exception as e:  # noqa: BLE001 -- any failure: use the reference path
        import warnings
        warnings.warn(f"escnn2: batched sampling matrix unavailable ({e}); using escnn's slow path")
        A = None
    return InvFourier(act, irreps=irreps, channels=1, grid=grid, sampling_matrix=A, **kwargs)


# Stacked grid matrices for a batch of irrepmaps normalised together. The set of
# stale irrepmaps is the same every training step, so this is built once.
_STACKED_CACHE = {}


def _stacked_matrices(acts):
    key = tuple((id(a), a.matrices_version()) for a in acts)
    hit = _STACKED_CACHE.get(key)
    if hit is None:
        if len(_STACKED_CACHE) > 64:
            _STACKED_CACHE.clear()
        hit = (
            torch.stack([a._stacked_A()[0] for a in acts]),
            torch.stack([a.Ainv for a in acts]),
        )
        _STACKED_CACHE[key] = hit
    return hit


class IrrepsMapFourierBLact(torch.nn.Module):
    def __init__(self, layer_id: Union[int, None], group: Group, L=2, L_out=None):
        """
        Module which computes the mapping between a basis irrep and irrep from
        Clebsch-Gordan decomposition through modeling the fourier transform of
        a bandlimited learnable likelihood distribution initialized as uniform
        over the group. This allows the kernels to break equivariance for
        specific parts of the group.

        Args:
            layer_id (int, None): id for the layer. Layers with the same id
                                share the degree of equivariance
            group (Group): the group of the basis
            L (int): Level of bandlimiting of the unnormalised Fourier
                            coefficients (parameters) in the likelihood
            L_out (int, default=None): Level of bandlimiting of the normalised
                                    Fourier coefficients. None sets L_out=L

        """
        super(IrrepsMapFourierBLact, self).__init__()
        self.key = (layer_id, str(group), L)
        self.layer_id = layer_id
        self.group = group
        # Dictionary of cached irrepsmap matrices
        self.c = {}
        # Dictionary of cached psi_fts
        self.psi_fts = {}
        # Dict of tensor product elements of irrep pairs
        self.psis = {}
        # set which contains the irrep pairs with empty bandlimited tensor
        # product
        self.empty_tensor_prod = set()
        self.dims = {}

        # Initialize activation function to ensure the parameters model a
        # true probability distribution
        L_out = L if L_out is None else L_out
        if group.order() > -1:
            rotation = getattr(group, "rotation_order", None)
            if rotation is None:
                rotation = group.order()
            L = min(L, rotation // 2)
            L_out = min(L_out, rotation // 2)
        self.L = L
        self.L_out = L_out
        try:
            self.in_irreps = group.bl_irreps(self.L)
            self.out_irreps = group.bl_irreps(self.L_out)
        except:
            self.in_irreps = group._irreps
            self.out_irreps = group._irreps

        self.act = gspaces.no_base_space(group)

        if self.group.continuous:
            N = group.bl_regular_representation(max(self.L, self.L_out)).size
        else:
            N = len(group.elements)

        if "D" in str(self.group) or (
            "SO" not in str(self.group) and "O" in str(self.group)
        ):
            N //= 2

        # Softmax non-linearity for normalisation

        # Use 'regular' samping whenever possible.
        # types = ["regular", "thomson"]
        # temp
        if "(3)" in str(self.group):
            self.grid_type = "thomson"
            use_identity_grid = True
            # Compensate for not perfectly regular grid sampling.
            N *= 2
        else:
            self.grid_type = "regular"
            use_identity_grid = True

        # Initialises Fourier-based softmax normalisation.
        self.N = N
        self.activation = FTSoftmaxNormalisation(
            self.act,
            irreps=self.in_irreps,
            out_irreps=self.out_irreps,
            channels=1,
            type=self.grid_type,
            use_identity_grid=use_identity_grid,
            N=self.N,
        )
        self.likelihood_mode = "grid"
        if LIKELIHOOD != "grid" and (isinstance(self.group, (SO3, O3))
                                     or (isinstance(self.group, (SO2, O2)) and LIKELIHOOD != "smoothed")):
            self.activation = self._quadrature_normalisation(LIKELIHOOD)
            self.likelihood_mode = LIKELIHOOD

        # Compute the initialization of Fourier coefficients under uniform
        # likelihood.
        self.in_size = 0
        fts = []
        for irrep in self.in_irreps:
            irrep = group.irrep(*irrep)
            d = irrep.size**2 // irrep.sum_of_squares_constituents
            ft = torch.ones(d) if irrep.is_trivial() else torch.zeros(d)
            self.in_size += d
            fts.append(ft)

        # Compute and stoirethe indices of the output irreps in the normalized
        # Fourier coefficients.
        self.psi_inds = {}
        self.out_size = 0
        block_maps = _fourier_block_maps(group, self.out_irreps)
        for irrep in self.out_irreps:
            irrep = group.irrep(*irrep)
            # vec(int lambda(g) psi(g) dg) = W f_psi: the block the solver needs (see _fourier_block_maps)
            self.register_buffer(f"_block_map_{irrep.id}", torch.from_numpy(block_maps[irrep.id]).float())
            d = irrep.size**2 // irrep.sum_of_squares_constituents
            self.psi_inds[irrep.id] = torch.tensor(
                range(self.out_size, self.out_size + d)
            )
            self.out_size += d

        # Store unnormalised Fourier coefficients as parameter
        self.fts_in = torch.nn.Parameter(torch.cat(fts), requires_grad=True)
        self._dev = self.fts_in.device

        # Register a flag which is set to True at init and when fts_in has been
        # updated. This will allow us to only recompute the normalized fourier
        # transform once forward pass.
        self.fts_in.register_hook(partial(set_grad_flag, self))

        if subgroup_applies(layer_id):
            assert LIKELIHOOD != "sos", "SUBGROUP does not constrain the extra functions of 'sos'"
            from torch.nn.utils import parametrize
            parametrize.register_parametrization(
                self, "fts_in", SubgroupProjection(group, self.in_irreps, self.out_irreps, *SUBGROUP, seed=layer_id))
            for p in self.likelihood_parameters():
                p.register_hook(partial(set_grad_flag, self))

        if POSITIVE_DEFINITE:
            assert SUBGROUP is None, "POSITIVE_DEFINITE with SUBGROUP is not supported"
            assert LIKELIHOOD != "sos", "POSITIVE_DEFINITE does not apply to the extra functions of 'sos'"
            self.psd = PSDProjection(group, self.in_irreps, skip_trivial=self.likelihood_mode != "square")

        # Is the normalisation grid an exact quadrature rule for the band (A^T A / N
        # = I)? Then the legacy KL estimate is exact on it; see KL_ESTIMATOR.
        A = self.activation.A
        gram = A.T @ A / A.shape[0]
        self._exact_grid = bool((gram - torch.eye(gram.shape[0])).abs().max() < 1e-4)
        _RECOMPUTE_FT[self] = True

    # Cached instances of this class.
    _cached_instances = {}

    @property
    def subgroup(self) -> Optional[SubgroupProjection]:
        """The SUBGROUP projection of this map's likelihood, if any."""
        if not hasattr(self, "parametrizations"):
            return None
        return next((p for p in self.parametrizations.fts_in if isinstance(p, SubgroupProjection)), None)

    @property
    def positive_definite(self) -> bool:
        """Is this map's likelihood constrained to positive-definite functions (POSITIVE_DEFINITE)?"""
        return getattr(self, "psd", None) is not None

    @torch.no_grad()
    def project_positive_definite_(self):
        """Project ``fts_in`` onto the positive-definite functions (no-op without POSITIVE_DEFINITE).
        Called by every refresh, i.e. once after each update, before the likelihood is used."""
        if self.positive_definite:
            leaf = self._leaf()
            leaf.copy_(self.psd.project(leaf.detach()))

    def _leaf(self) -> torch.Tensor:
        """The parameter behind ``fts_in`` (with SUBGROUP, ``fts_in`` is recomputed from it on
        every access: use this for device / dtype checks on the hot path)."""
        if hasattr(self, "parametrizations"):
            return self.parametrizations.fts_in.original
        return self.fts_in

    def likelihood_parameters(self) -> List[torch.nn.Parameter]:
        """The leaf parameters that define the likelihood: ``fts_in`` (with SUBGROUP its
        unconstrained original and the learnt axis), and the extra functions of "sos"."""
        out = [self._leaf()]
        sg = self.subgroup
        if sg is not None and sg.learn_axis:
            out.append(sg.axis_rotation)
        extra = getattr(self.activation, "extra", None)
        if extra is not None:
            out.append(extra)
        return out

    def _quadrature_normalisation(self, mode: str) -> QuadratureNormalisation:
        """The normalisation of LIKELIHOOD ``mode`` on the KL quadrature points."""
        from scipy.spatial.transform import Rotation
        G = self.group
        if mode in ("square", "sos") and self.L_out < 2 * self.L:
            warnings.warn(f"LIKELIHOOD='square' with L_out={self.L_out} < 2 L={2 * self.L}: "
                          "the band-limited likelihood is truncated")
        A_in = _kl_sampling_matrix(G, self.in_irreps, KL_QUADRATURE_POINTS)
        A_out = _kl_sampling_matrix(G, self.out_irreps, KL_QUADRATURE_POINTS)
        if isinstance(G, (SO3, O3)):
            # a cluster around the identity (as FTSoftmaxNormalisation's identity grid) and the identity itself
            rv = Rotation.from_quat(np.random.default_rng(1).normal(0, 0.1, (100, 4)) + [0, 0, 0, 1]).as_rotvec()
            flips = np.zeros(len(rv), dtype=int) if isinstance(G, O3) else None
            A_id = torch.as_tensor(sampling_matrix_so3(G, self.in_irreps, rv, flips))
            A_e = torch.as_tensor(sampling_matrix_so3(G, self.in_irreps, np.zeros((1, 3)),
                                                      np.zeros(1, dtype=int) if flips is not None else None))
        else:   # SO(2) / O(2)
            angles = np.random.default_rng(1).normal(0, 0.2, 100)
            elems = [G.element(a) if isinstance(G, SO2) else G.element((0, a)) for a in angles]
            act = gspaces.no_base_space(G)
            A_id = InvFourier(act, channels=1, irreps=self.in_irreps, grid=elems).A
            A_e = InvFourier(act, channels=1, irreps=self.in_irreps, grid=[G.identity]).A
        scales = None
        if mode == "smoothed":
            scales = vallee_poussin_scales(self.out_irreps, [G.irrep(*i).size for i in self.out_irreps], self.L_out)
        qn = QuadratureNormalisation(A_in, A_out, A_id, A_e, mode, scales, n_extra=SOS_COMPONENTS - 1)
        if mode == "sos":
            qn.extra.register_hook(partial(set_grad_flag, self))      # mark dirty on update, as fts_in
        return qn

    def __call__(self, j_basis, j_cg):
        """ """
        return self.forward(j_basis, j_cg)

    def kl_divergence(self, other: Optional["IrrepsMapFourierBLact"]) -> torch.Tensor:
        """
        Computes the KL-divergence between itself and another instance of
        IrrepsMapFourierBLact. The other (usually from a previous layer) is
        considered constant. TODO: allow Kl-divergence between varying groups

        Args:
            other (IrrepsMapFourierBLact): Other mapping to compute
            KL-divergence against. If None, uniform likelihood is used.
        """
        if other is not None:
            assert isinstance(other, IrrepsMapFourierBLact)
        # fp32 even under torch.autocast, which would run the dot products below in
        # half precision: like the normalisation, the KL terms are part of the
        # likelihood path (see benchmarks/README.md, "Precision and AMP").
        with torch.autocast(device_type=self.fts_in.device.type, enabled=False):
            if self.kl_estimator() == "quadrature":
                return self._kl_divergence_quadrature(other)
            return self._kl_divergence_legacy(other)

    def kl_estimator(self) -> str:
        """The estimator :meth:`kl_divergence` uses for this map (see ``KL_ESTIMATOR``)."""
        if KL_ESTIMATOR == "auto":
            return "legacy" if getattr(self, "_exact_grid", True) else "quadrature"
        assert KL_ESTIMATOR in ("legacy", "quadrature"), KL_ESTIMATOR
        return KL_ESTIMATOR

    def _kl_logits(self, n_points: int) -> torch.Tensor:
        """The likelihood's logits at the fixed KL quadrature points."""
        A = _kl_sampling_matrix(self.group, self.in_irreps, n_points)
        cached = getattr(self, "_kl_A", None)
        if cached is None or cached.device != self.fts_in.device or cached.shape != A.shape:
            # non-persistent buffer: follows .to(), stays out of state_dict
            self.register_buffer("_kl_A", A.to(self.fts_in.device), persistent=False)
        return self._kl_A @ self.fts_in.flatten().to(self._kl_A.dtype)

    def _kl_log_density(self) -> torch.Tensor:
        """log of the likelihood, normalised over the KL quadrature points."""
        if isinstance(self.activation, QuadratureNormalisation):
            self._kl_logits(KL_QUADRATURE_POINTS)              # places the cached matrix
            return self.activation.log_density(self.fts_in, self._kl_A)
        return torch.log_softmax(self._kl_logits(KL_QUADRATURE_POINTS), 0)

    def _kl_divergence_quadrature(self, other: Optional["IrrepsMapFourierBLact"]) -> torch.Tensor:
        """KL(p || q) as a discrete KL over KL_QUADRATURE_POINTS fixed Haar points.

        ``p_g = softmax(logits)_g``: the likelihood's normalised density at the points
        (uniform weights). Non-negative, independent of the logits' constant offset.
        ``other`` (a previous layer) is treated as constant, as in the legacy version.
        """
        if other is not None and other.group != self.group:
            return torch.tensor(0)
        log_p = self._kl_log_density()
        if other is None:
            log_q = torch.full_like(log_p, -float(np.log(log_p.numel())))
        else:
            with torch.no_grad():
                log_q = other._kl_log_density()
        return (log_p.exp() * (log_p - log_q)).sum()

    def _kl_divergence_legacy(self, other: Optional["IrrepsMapFourierBLact"]) -> torch.Tensor:
        """The original estimator: <fts_out, fts_in> - z - <fts_out, q> + z_q, with
        fts_out the least-squares fit of the density on the normalisation grid.
        Exact on grids that are exact quadrature rules (2D groups); biased otherwise
        (see KL_ESTIMATOR)."""
        p_ll = self.fts_in.flatten()
        p_distr = self.fts_out
        log_zp = self.activation.z
        min_len_p = min(p_ll.shape[0], p_distr.shape[0])
        p_prod = p_distr[:min_len_p] @ p_ll[:min_len_p] - log_zp

        # Assume a uniform likelihood
        if other is None:
            q_ll = torch.tensor([1]).to(p_ll)
            log_zq = 1

        # TODO: Support different groups
        elif other.group != self.group:
            return torch.tensor(0)
        else:
            q_ll = other.fts_in.detach().flatten()
            log_zq = other.activation.z.detach()

        min_len_q = min(p_distr.shape[0], q_ll.shape[0])
        out = p_prod - p_distr[:min_len_q] @ q_ll[:min_len_q] + log_zq
        return out

    def get_distribution(
        self, n: int = 100, sphere: bool = False, grad: bool = False, n_theta: int = 4
    ) -> Tuple[np.ndarray, np.ndarray, Optional[Dict]]:
        """Obtains a sampled learnt likelihood distribution from Fourier
        coefficients. Generates a uniform grid of n rotations over each of the
        rotation axes (isolated) for 2D and 3D groups. Also allows generating
        a grid of n_theta * (n ** 2) points over the entire 3D rotation group
        through Euler vectors.
        Args:
            n (int, default=100): Determines the number of points. n is
                                effectively doubled for reflection groups
            sphere (bool, default=False): determines whether to sample over
                                        the entire 3D group if applicable
            grad (bool, default=False): determines whether to keep gradients
            n_theta (int, default=4): Number of rotations along each unit vector
                                    for 3D rotation groups.

        Returns:
            f (np.array): sampled signal of shape [nr_rotation_axes, n] or [nr_rotation_axes, 2n]
            elements (np.array): corresponding rotation elements of sampled signal f.
            sphere_dict (Dict or None): Dictionary containing sampled signal over Euler
                vectors; None unless ``sphere`` is set and the group is 3D.
        """
        with torch.enable_grad() if grad else torch.no_grad():
            # Obtains inverse fourier transform function with same sampling if available.
            if (
                "inv_fourier_fn" in self.__dict__
                and self.__dict__.get("sampling_n") == n
                and self.__dict__.get("sampling_n_theta") == n_theta
            ):
                invfourier_fn = self.__dict__["inv_fourier_fn"]
            else:
                grid = None
                # For 3D groups.
                if isinstance(self.group, (SO3, O3)):
                    # Inv_fourier for the seperate rotation angles.
                    invfourier_fn = _shared_inv_fourier(
                        ("axes", str(self.group), tuple(self.out_irreps), n),
                        lambda: _inv_fourier_3d(
                            self.act,
                            self.out_irreps,
                            *_axes_grid_3d(self.group, n, n_theta),
                            type=self.grid_type,
                            parametrization="XYZ",
                            N=n,
                        ),
                    )
                # 2D case
                else:
                    # Inv_fourier function
                    invfourier_fn = InvFourier(
                        self.act,
                        irreps=self.out_irreps,
                        channels=1,
                        grid=grid,
                        type=self.grid_type,
                        N=n,
                    )

                self.__dict__["inv_fourier_fn"] = invfourier_fn   # not a submodule, see above
                self.__dict__["sampling_n"] = n
                self.__dict__["sampling_n_theta"] = n_theta

            ft_coeffs = invfourier_fn.in_type(self.fts_out[None, :].detach().cpu())
            # Construct sampled likelihood over the sphere. The sphere sampler (~40k
            # elements for n=100) is only built when asked for. Kept out of the module
            # tree (plain __dict__ entry, not a submodule): it holds only a constant
            # sampling matrix (~27 MB for SO(3), L_out=4, n=100), which as a registered
            # submodule went into every state_dict / checkpoint.
            if sphere and isinstance(self.group, (SO3, O3)):
                self.__dict__["inv_fourier_fn3d"] = _shared_inv_fourier(
                    ("3d", str(self.group), tuple(self.out_irreps), n, n_theta),
                    lambda: _inv_fourier_3d(
                        self.act,
                        self.out_irreps,
                        *_sphere_grid_3d(self.group, n, n_theta),
                        type=self.grid_type,
                        parametrization="EV",
                        N=n,
                    ),
                )
            if "inv_fourier_fn3d" in self.__dict__ and sphere:
                f_3d = self.inv_fourier_fn3d(ft_coeffs).flatten().numpy()
                factor = len(f_3d) // (n**2 * n_theta)
                grid_3d = self.inv_fourier_fn3d.grid[-(n**2) * n_theta * factor :]
                grid_3d_ids = self.inv_fourier_fn3d.grid[: -(n**2) * n_theta * factor]
                sphere_data = {
                    "f": f_3d[len(grid_3d_ids) :],
                    "f_id": f_3d[: len(grid_3d_ids)],
                    "grid": grid_3d,
                    "grid_id": grid_3d_ids,
                    "n": n,
                    "n_theta": n_theta,
                }
            else:
                sphere_data = None

            # Sampled signal for each rotation axis.
            f = invfourier_fn(ft_coeffs).flatten().cpu().numpy()

            # Determine group element labels
            if isinstance(self.group, O2):
                elements = np.concatenate(
                    [
                        np.linspace(0, 2 * np.pi, n, endpoint=False),
                        np.linspace(2 * np.pi, 4 * np.pi, n, endpoint=False),
                    ]
                ).reshape(1, -1)
                f = f.reshape(1, -1)
            elif isinstance(self.group, SO2):
                elements = np.linspace(0, 2 * np.pi, n).reshape(1, -1)
                f = f.reshape(1, -1)
            elif isinstance(self.group, CyclicGroup):
                elements = np.linspace(
                    0, 2 * np.pi, self.group.order(), endpoint=False
                ).reshape(1, -1)
                f = f.reshape(1, -1)
            elif isinstance(self.group, DihedralGroup):
                elements = np.concatenate(
                    [
                        np.linspace(
                            0, 2 * np.pi, self.group.order() // 2, endpoint=False
                        ),
                        np.linspace(
                            2 * np.pi,
                            4 * np.pi,
                            self.group.order() // 2,
                            endpoint=False,
                        ),
                    ]
                ).reshape(1, -1)
                f = f.reshape(1, -1)
            elif isinstance(self.group, O3):
                elements = np.concatenate(
                    [
                        np.linspace(0, np.pi, n // 2),
                        np.linspace(np.pi, 2 * np.pi, n // 2),
                        np.linspace(2 * np.pi, 3 * np.pi, n // 2),
                        np.linspace(3 * np.pi, 4 * np.pi, n // 2),
                    ]
                    * 3
                ).reshape(3, -1)
                f = f.reshape(3, -1)
            elif isinstance(self.group, SO3):
                elements = np.concatenate(
                    [
                        np.linspace(0, np.pi, n // 2),
                        np.linspace(np.pi, 2 * np.pi, n // 2),
                    ]
                    * 3
                ).reshape(3, -1)
                f = f.reshape(3, -1)
            return f, elements, sphere_data

    def _needs_refresh(self) -> bool:
        # escnn2.tied_breaking evaluates the expansion with injected fts_out vectors (possibly under
        # torch.func.vmap); never refresh (overwrite) them while they are in place.
        if self in _NO_REFRESH:
            return False
        # The third condition guards a silent-wrong-gradient case: if fts_out was
        # last computed inside torch.no_grad() (an eval pass, a normalisation probe)
        # the dirty flag was cleared along with it, so a subsequent training forward
        # would reuse a detached fts_out and never propagate a gradient to fts_in.
        if _RECOMPUTE_FT[self] or self._dev != self._leaf().device:
            return True
        fts_out = getattr(self, "fts_out", None)
        return (
            torch.is_grad_enabled()
            and self._leaf().requires_grad
            and fts_out is not None
            and fts_out.grad_fn is None
        )

    def _refresh_fts(self):
        """Recompute the normalised coefficients ``fts_out`` from ``fts_in``.

        Every other irrepmap that is also stale and shares this one's grid layout
        is refreshed in the same call: the normalisation is ~40 tiny ops per
        likelihood, so one batched autograd node for the whole model (typically one
        likelihood per layer) replaces dozens of separate ones. A peer refreshed
        early serves its cached value when its own layer runs, exactly as it would
        after refreshing itself. Peers whose outputs end up unused get no gradient
        (see ``_BatchedFTSoftmaxFn``), so pulling one in has no side effects.
        """
        self.project_positive_definite_()
        if not _fnl.FUSE_NORMALISATION or not isinstance(self.activation, FTSoftmaxNormalisation):
            peers = [self]
            # Call the tensor-level core directly: wrapping this in a GeometricTensor
            # only to unwrap it again costs more Python time than the arithmetic.
            outs = [self.activation.normalise(self.fts_in.view(1, 1, -1))]
        else:
            key = self.activation.batch_key()
            peers = [self] + [
                im for im in _RECOMPUTE_FT
                if im is not self
                and im._leaf().device == self._leaf().device
                and im._leaf().dtype == self._leaf().dtype
                and isinstance(im.activation, FTSoftmaxNormalisation)
                and im._needs_refresh()
                and im.activation.batch_key() == key
            ]
            for im in peers[1:]:
                im.project_positive_definite_()
            A_all, Ainv = _stacked_matrices([im.activation for im in peers])
            outs = normalise_batched(
                [im.activation for im in peers], [im.fts_in for im in peers], A_all, Ainv
            )

        for im, fts_out in zip(peers, outs):
            # Remove cached maps
            im.c = {}
            im.psi_fts = {}
            fts_out = fts_out.flatten()
            if im.subgroup is not None:
                fts_out = im.subgroup.project_out(fts_out)
            if "fts_out" in im._buffers:
                im._buffers["fts_out"] = fts_out
            else:
                im.register_buffer("fts_out", fts_out)
            if hasattr(im.activation, "identity_val"):
                im.shift_loss = -im.activation.identity_val
            else:
                im.shift_loss = torch.tensor(0)
            _RECOMPUTE_FT[im] = False
            im._dev = im._leaf().device

    def get_fourier_transforms(
        self, psis: List[IrreducibleRepresentation]
    ) -> List[torch.Tensor]:
        """
        Computes/retrieves the Fourier coefficients int lambda(g) psi(g) dg of the
        normalised likelihood lambda = A_out @ fts_out for each irrep in psis: the
        blocks the Wigner-Eckart solver needs (see _fourier_block_maps).

        Args:
            - psis (list[IrreducibleRepresentation]): list of irreps
        Returns:
            - fts_out_list (list[Torch.tensor]): list of normalized fourier coefficients
        """
        # Only recompute the normalization of the fts when update was performed
        # or device changed.
        if self._needs_refresh():
            self._refresh_fts()

        fts_out = self.fts_out
        # Gather fts of psis
        fts_out_list = []
        for psi in psis:
            if psi.id in self.psi_fts:
                full_fts = self.psi_fts[psi.id]
            else:
                # int lambda(g) psi(g) dg, lambda = A_out @ fts_out (see _fourier_block_maps)
                W = getattr(self, f"_block_map_{psi.id}")
                # fp32 under autocast, as the rest of the likelihood path (benchmarks/README.md section 7)
                with torch.autocast(device_type=fts_out.device.type, enabled=False):
                    full_fts = (W.to(fts_out.dtype) @ fts_out[self.psi_inds[psi.id]]).view(psi.size, psi.size)
                self.psi_fts[psi.id] = full_fts
            fts_out_list.append(full_fts)
        return fts_out_list

    def get_bandlimited_tp(
        self,
        j_basis: Union[IrreducibleRepresentation, Tuple],
        j_cg: Union[IrreducibleRepresentation, Tuple],
        change_basis: torch.Tensor,
        change_basis_inv: torch.tensor,
    ) -> Tuple[List[IrreducibleRepresentation], torch.tensor, torch.tensor, np.array]:
        """Computes the bandlimited list of irreps in the tensor product of
        j_basis and j_cg. Filters out the columns and rows of the change of
        basis and inverse change of basis

        Args:
            - j_basis (IrreducibleRepresentation): irrep of the basis
            - j_cg (IrreducibleRepresentation): irrep of CG-decomposition
            - change_basis (torch.Tensor): change of basis matrix
            - change_basis_inv (torch.Tensor): inverse of change of basis matrix
        Returns:
            - psis (list[IrreducibleRepresentation])
            - change_basis (torch.tensor): masked change of basis
            - change_basis_inv (torch.tensor): masked inverse change of basis
            - change_basis_inds (np.array): mask used to mask the change of basis.
        """
        # Compute tensor product
        psis = [self.group.irrep(*irrep) for irrep in j_basis.tensor(j_cg).irreps]

        # Filter irreps based on maximum frequency
        psi_inds = [psi.id in self.group.bl_irreps(self.L_out) for psi in psis]

        # If all irreps are filtered.
        if sum(psi_inds) == 0:
            return None, None, None, None

        # Compute the corresponding boolean indices for the change of basis matrix
        sizes = [psi.size for psi in psis]
        change_basis_inds = [[psi_ind] * size for psi_ind, size in zip(psi_inds, sizes)]
        change_basis_inds = np.asarray(
            [ind for indlist in change_basis_inds for ind in indlist]
        )

        # Apply masking and return
        psis = [psi for i, psi in enumerate(psis) if psi_inds[i]]

        return (
            psis,
            change_basis[:, change_basis_inds],
            change_basis_inv[change_basis_inds],
            change_basis_inds,
        )

    def get_vars(
        self,
        j_basis: IrreducibleRepresentation,
        j_cg: IrreducibleRepresentation,
    ) -> Tuple[Optional[List[IrreducibleRepresentation]], Optional[torch.Tensor]]:
        r"""
        Computes (or obtains the cached) bandlimited tensor product of ``j_basis``
        and ``j_cg`` and the matching columns of its change of basis -- the two
        ingredients :meth:`forward` needs to build the irrep mapping
        :math:`c^{jJ}` between the pair.

        In the Wigner-Eckart solution of the kernel constraint, ``j_basis`` is the
        irrep :math:`j` labelling a steerable harmonic of the kernel basis, and
        ``j_cg`` an irrep :math:`J` in the Clebsch-Gordan decomposition of the tensor
        product of the layer's output and input irreps
        (``group._tensor_product_irreps(m, n)`` in the Wigner-Eckart solvers). The
        mapping between the two is a linear combination of the irreps
        :math:`\psi \in j \otimes J`, weighted by the learnt likelihood's Fourier
        coefficients on :math:`\psi`; only the irreps within the output bandlimit
        ``L_out`` carry coefficients, so the tensor product is restricted to those
        (see :meth:`get_bandlimited_tp`), together with the columns of the change of
        basis :math:`j \otimes J \to \bigoplus_\psi \psi` that belong to them.

        Results are cached per pair: the change of basis as the buffer
        ``_change_of_basis_{key}``, the irreps in ``self.psis[key]``, and the
        mapping's width (number of kept change-of-basis columns) in
        ``self.dims[key]``, where ``key = f"{j_basis.id}{j_cg.id}"``. A pair whose
        bandlimited tensor product is empty is recorded in ``self.empty_tensor_prod``
        and gets a zero-width ``_empty_c_{key}`` buffer of shape
        ``(0, j_basis.size, j_cg.size)``, which :meth:`forward` returns for it.
        The (unrestricted) inverse change of basis is computed by
        :meth:`get_bandlimited_tp` but not kept: :meth:`forward` only needs the
        forward direction.

        Args:
            - j_basis (IrreducibleRepresentation): irrep :math:`j` of a steerable
              harmonic of the kernel basis
            - j_cg (IrreducibleRepresentation): irrep :math:`J` in the
              Clebsch-Gordan decomposition of the output and input irreps' tensor
              product

        Returns:
            - psis (list[IrreducibleRepresentation] or None): the irreps of
              :math:`j \otimes J` within the bandlimit ``L_out``, in the order of
              the change-of-basis columns; ``None`` if there are none
            - change_basis (torch.Tensor or None): the change of basis of
              :math:`j \otimes J` restricted to the columns of ``psis``, shape
              ``(j_basis.size * j_cg.size, sum(psi.size for psi in psis))``;
              ``None`` if the bandlimited tensor product is empty
        """
        key = f"{j_basis.id}{j_cg.id}"
        # Empty bandlimited tensor product.
        if key in self.empty_tensor_prod:
            return None, None
        # Cache results.
        elif not hasattr(self, f"_change_of_basis_{key}"):
            j_tensor = j_basis.tensor(j_cg)
            change_basis, change_basis_inv = (
                torch.from_numpy(j_tensor.change_of_basis).float(),
                torch.from_numpy(j_tensor.change_of_basis_inv).float(),
            )

            # Compute bandlimited tensor product between irreppair
            (
                self.psis[key],
                change_basis,
                change_basis_inv,
                mask,
            ) = self.get_bandlimited_tp(j_basis, j_cg, change_basis, change_basis_inv)

            size_j_cg = j_cg.size
            size_j_basis = j_basis.size
            # Empty bandlimited tensor product.
            if mask is None:
                self.register_buffer(
                    f"_empty_c_{key}", torch.zeros(0, size_j_basis, size_j_cg)
                )
                self.empty_tensor_prod.add(key)

            self.register_buffer(f"_change_of_basis_{key}", change_basis)
            self.dims[key] = 0 if mask is None else int(sum(mask))

        # Obtain cached results
        change_basis = getattr(self, f"_change_of_basis_{key}")
        psis = self.psis[f"{key}"]

        return psis, change_basis

    def dim(
        self,
        j_basis: Union[IrreducibleRepresentation, Tuple],
        j_cg: Union[IrreducibleRepresentation, Tuple],
    ) -> int:
        j_basis = self.group.irrep(*self.group.get_irrep_id(j_basis))
        j_cg = self.group.irrep(*self.group.get_irrep_id(j_cg))
        key = f"{j_basis.id}{j_cg.id}"
        if key not in self.dims:
            self(j_basis, j_cg)

        return self.dims[key]

    def forward(
        self,
        j_basis: Union[IrreducibleRepresentation, Tuple],
        j_cg: Union[IrreducibleRepresentation, Tuple],
    ) -> torch.tensor:
        """
        Computes the mapping between j_basis and j_cg.

        Args:
            - j_basis (IrreducibleRepresentation): irrep of the basis
            - j_cg (IrreducibleRepresentation): irrep of the TODO

        Returns:
            - c_jj (torch.tensor): mapping between the irreppair.
        """
        j_basis = self.group.irrep(*self.group.get_irrep_id(j_basis))
        j_cg = self.group.irrep(*self.group.get_irrep_id(j_cg))
        psis, change_basis = self.get_vars(j_basis, j_cg)
        key = f"{j_basis.id}{j_cg.id}"
        # Empty bandlimited tensor product
        if psis is None:
            # print(j_basis, j_cg)
            c_jj = getattr(self, f"_empty_c_{key}")
        # Return cashed irrepsmapping if it is already generated on the current parameter update
        elif (
            not _RECOMPUTE_FT[self]
            and self._dev == self._leaf().device
            and key in self.c
        ):
            c_jj = self.c[key]
        else:
            # print(
            #     not _RECOMPUTE_FT[self],
            #     self._dev == self.fts_in.device,
            #     key in self.c,
            # )
            assert change_basis is not None  # None only with psis None, handled above
            fts = self.get_fourier_transforms(psis)

            psi_ft_block = torch.block_diag(*fts)
            p_jj = change_basis @ psi_ft_block

            size_j_cg = j_cg.size
            size_j_basis = j_basis.size

            p_jj = p_jj.view(size_j_basis, size_j_cg, change_basis.shape[1])
            # Allows .view() in favour of reshape in future calls
            c_jj = p_jj.permute(2, 0, 1).contiguous()

            self.c[key] = c_jj
        return c_jj

    def __hash__(self):
        """Hashing function for cashing purpose."""
        return (
            hash(self.layer_id)
            + hash(str(self.group))
            + hash(self.L * 1000)
            + hash(self.L_out * 1000000)
        )

    @classmethod
    def _generator(
        cls,
        layer_id: Union[int, None],
        group: Group,
        L: int = 2,
        L_out: Union[int, None] = None,
    ) -> "IrrepsMapFourierBLact":
        key = layer_id, str(group), L
        if key not in cls._cached_instances:
            cls._cached_instances[key] = IrrepsMapFourierBLact(
                layer_id, group, L=L, L_out=L_out
            )

        return cls._cached_instances[key]


# DEPRECATED BELOW


class IrrepsMapFourierBL(torch.nn.Module):
    def __init__(self, layer_id: Union[int, None], group: Group):
        super(IrrepsMapFourierBL, self).__init__()
        self.layer_id = layer_id
        self.group = group
        self.fts = torch.nn.ParameterDict({})
        self.shared = True
        self.identifier = defaultdict(int)
        self.psis = {}
        self.empty_tensor_prod = set()

    _cached_instances = {}

    def __call__(self, j_basis, j_cg):
        return self.forward(j_basis, j_cg)

    def get_fourier_transforms(self, psis):
        fts = []
        for psi in psis:
            if str(psi.id) not in self.fts:
                d = psi.size
                self.fts[str(psi.id)] = torch.nn.Parameter(
                    (torch.ones(d, d) if psi.is_trivial() else torch.zeros(d, d)),
                    requires_grad=True,
                )
            fts.append(self.fts[str(psi.id)])
        return fts

    def get_bandlimited_tp(self, j_basis, j_cg, change_basis, change_basis_inv, L=4):
        psis = [
            self.group.irrep(*irrep)
            for irrep, _ in self.group._tensor_product_irreps(j_basis, j_cg)
        ]

        psi_inds = [
            True if not any(list(f > L for f in psi.id)) else False for psi in psis
        ]

        if sum(psi_inds) == 0:
            return None, None, None, None

        sizes = [psi.size for psi in psis]

        change_basis_inds = [[psi_ind] * size for psi_ind, size in zip(psi_inds, sizes)]

        change_basis_inds = np.asarray(
            [ind for indlist in change_basis_inds for ind in indlist]
        )

        psis = [psi for i, psi in enumerate(psis) if psi_inds[i]]

        return (
            psis,
            change_basis[:, change_basis_inds],
            change_basis_inv[change_basis_inds],
            change_basis_inds,
        )

    def get_vars(
        self,
        j_basis: IrreducibleRepresentation,
        j_cg: IrreducibleRepresentation,
    ):
        key = f"{j_basis.id}{j_cg.id}"
        if key in self.empty_tensor_prod:
            return None, None, None

        elif not hasattr(self, f"_w_{key}"):
            j_tensor = j_basis.tensor(j_cg)
            size_j_cg = j_cg.size
            size_j_basis = j_basis.size
            change_basis, change_basis_inv = (
                torch.from_numpy(j_tensor.change_of_basis).float(),
                torch.from_numpy(j_tensor.change_of_basis_inv).float(),
            )

            (
                self.psis[key],
                change_basis,
                change_basis_inv,
                mask,
            ) = self.get_bandlimited_tp(j_basis, j_cg, change_basis, change_basis_inv)

            if mask is None:
                self.register_buffer(
                    f"_c_{key}", torch.zeros(1, size_j_basis, size_j_cg)
                )
                self.empty_tensor_prod.add(key)

            self.register_buffer(f"_change_of_basis_{key}", change_basis)
            self.register_buffer(f"_change_of_basis_inv_{key}", change_basis_inv)

            w = (
                change_basis_inv @ torch.eye(size_j_basis).flatten()
                if j_basis == j_cg
                else torch.ones(size_j_basis * size_j_cg)[mask]
            )
            self.register_buffer(f"_w_{key}", w)

        change_basis = getattr(self, f"_change_of_basis_{key}")
        change_basis_inv = getattr(self, f"_change_of_basis_inv_{key}")
        w = getattr(self, f"_w_{key}")
        psis = self.psis[f"{key}"]

        return psis, change_basis, w

    def forward(
        self,
        j_basis: Union[IrreducibleRepresentation, Tuple],
        j_cg: Union[IrreducibleRepresentation, Tuple],
    ) -> "torch.tensor":
        j_basis = self.group.irrep(*self.group.get_irrep_id(j_basis))
        j_cg = self.group.irrep(*self.group.get_irrep_id(j_cg))

        psis, change_basis, w = self.get_vars(j_basis, j_cg)
        if psis is None:
            c_jj = getattr(self, f"_c_{j_basis.id}{j_cg.id}")
        else:
            fts = self.get_fourier_transforms(psis)

            psi_ft_block = torch.block_diag(*fts)

            p_jj = change_basis @ psi_ft_block  # @ change_basis_inv

            size_j_cg = j_cg.size
            size_j_basis = j_basis.size

            p_jj = p_jj.view(size_j_basis, size_j_cg, change_basis.shape[1])
            # print(j_basis, j_cg)
            # print(psi_ft_block.detach().cpu().numpy())
            # print(change_basis.cpu().numpy())
            # print(p_jj.permute(2, 0, 1).detach().cpu().numpy())
            c_jj = (p_jj @ w)[None, :]

        return c_jj

    @classmethod
    def _generator(
        cls, layer_id: Union[int, None], basis: SteerableFiltersBasis
    ) -> "IrrepsMapFourierBL":
        key = layer_id, str(basis.group)

        if key not in cls._cached_instances:
            cls._cached_instances[key] = IrrepsMapFourierBL(layer_id, basis.group)

        return cls._cached_instances[key]


class IrrepsMapFourier(torch.nn.Module):
    def __init__(self, layer_id: Union[int, None], group: Group):
        super(IrrepsMapFourier, self).__init__()
        self.layer_id = layer_id
        self.group = group
        self.fts = torch.nn.ParameterDict({})
        self.shared = True
        self.identifier = defaultdict(int)
        self.psis = {}

    _cached_instances = {}

    def __call__(self, j_basis, j_cg):
        return self.forward(j_basis, j_cg)

    def get_fourier_transforms(self, psis):
        fts = []
        for psi in psis:
            if str(psi.id) not in self.fts:
                d = psi.size
                self.fts[str(psi.id)] = torch.nn.Parameter(
                    (torch.ones(d, d) if psi.is_trivial() else torch.zeros(d, d)),
                    requires_grad=True,
                )

            fts.append(self.fts[str(psi.id)])

        return fts

    def get_vars(
        self,
        j_basis: IrreducibleRepresentation,
        j_cg: IrreducibleRepresentation,
    ):
        key = f"{j_basis.id}{j_cg.id}"
        if not hasattr(self, f"_change_of_basis_{j_basis.id}{j_cg.id}"):
            self.psis[key] = [
                self.group.irrep(*irrep)
                for irrep, _ in self.group._tensor_product_irreps(j_basis, j_cg)
            ]
            j_tensor = j_basis.tensor(j_cg)
            change_basis, change_basis_inv = (
                torch.from_numpy(j_tensor.change_of_basis).float(),
                torch.from_numpy(j_tensor.change_of_basis_inv).float(),
            )
            self.register_buffer(f"_change_of_basis_{key}", change_basis)
            self.register_buffer(f"_change_of_basis_inv_{key}", change_basis_inv)
            size_j_cg = j_cg.size
            size_j_basis = j_basis.size
            w = (
                change_basis_inv @ torch.eye(size_j_basis).flatten()
                if j_basis == j_cg
                else torch.ones(size_j_basis * size_j_cg)
            )
            self.register_buffer(f"_w_{key}", w)

        change_basis = getattr(self, f"_change_of_basis_{key}")
        change_basis_inv = getattr(self, f"_change_of_basis_inv_{key}")
        w = getattr(self, f"_w_{key}")
        psis = self.psis[f"{key}"]

        return psis, change_basis, w

    def forward(
        self,
        j_basis: Union[IrreducibleRepresentation, Tuple],
        j_cg: Union[IrreducibleRepresentation, Tuple],
    ) -> "torch.tensor":
        j_basis = self.group.irrep(*self.group.get_irrep_id(j_basis))
        j_cg = self.group.irrep(*self.group.get_irrep_id(j_cg))

        psis, change_basis, w = self.get_vars(j_basis, j_cg)
        fts = self.get_fourier_transforms(psis)

        psi_ft_block = torch.block_diag(*fts)

        p_jj = change_basis @ psi_ft_block  # @ change_basis_inv

        size_j_cg = j_cg.size
        size_j_basis = j_basis.size

        p_jj = p_jj.reshape(size_j_basis, size_j_cg, size_j_basis * size_j_cg)
        # print(j_basis, j_cg)
        # print(psi_ft_block.detach().cpu().numpy())
        # print(change_basis.cpu().numpy())
        # print(p_jj.permute(2, 0, 1).detach().cpu().numpy())
        p_jj = (p_jj @ w)[None, :]

        return p_jj

    @classmethod
    def _generator(
        cls, layer_id: Union[int, None], basis: SteerableFiltersBasis
    ) -> "IrrepsMapFourier":
        key = layer_id, str(basis.group)

        if key not in cls._cached_instances:
            cls._cached_instances[key] = IrrepsMapFourier(layer_id, basis.group)

        return cls._cached_instances[key]


class IrrepsMap:
    def __init__(self, layer_id: Union[int, None], group: Group):
        self.layer_id = layer_id
        self.group = group
        self.c = {}
        self.shared = True
        self.identifier = defaultdict(int)

    _cached_instances = {}

    def __call__(self, j_basis, j_cg):
        return self.forward(j_basis, j_cg)

    def forward(
        self,
        j_basis: Union[IrreducibleRepresentation, Tuple],
        j_cg: Union[IrreducibleRepresentation, Tuple],
    ) -> "torch.nn.Parameter":
        j_basis = self.group.get_irrep_id(j_basis)
        j_cg = self.group.get_irrep_id(j_cg)
        id_key = f"{(j_basis, j_cg)}"
        if not self.shared:
            self.identifier[id_key] += 1
        key = f"{self.layer_id} {(j_basis, j_cg)} {self.identifier[id_key]}"
        if key not in self.c:
            size_j_cg = self.group.irrep(*j_cg).size
            size_j_basis = self.group.irrep(*j_basis).size
            param = (
                torch.eye(size_j_basis, size_j_cg).reshape(1, size_j_basis, size_j_cg)
                if j_cg == j_basis
                else torch.zeros((1, size_j_basis, size_j_cg), dtype=torch.float32)
            )
            self.c[key] = torch.nn.Parameter(param)
        return self.c[key]

    @classmethod
    def _generator(
        cls, layer_id: Union[int, None], basis: SteerableFiltersBasis
    ) -> "IrrepsMap":
        key = layer_id, str(basis.group)

        if key not in cls._cached_instances:
            cls._cached_instances[key] = IrrepsMap(layer_id, basis.group)

        return cls._cached_instances[key]
