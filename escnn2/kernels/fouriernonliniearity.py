from escnn.group import *
from escnn.gspaces import *
from escnn.nn import FieldType
from escnn.nn import GeometricTensor

from escnn.nn.modules.equivariant_module import EquivariantModule

import torch
import torch.nn.functional as F

from typing import List, Optional, Tuple, Any, cast

import numpy as np
from functools import partial

__all__ = ["FourierPointwise", "FourierELU"]

# Normalise learnt likelihoods with the single-node autograd Function below, batched
# over all irrepmaps that share a grid layout. Disable for A/B measurement against
# the plain autograd implementation.
FUSE_NORMALISATION = True


class _BatchedFTSoftmaxFn(torch.autograd.Function):
    r"""Fused forward/backward of :meth:`FTSoftmaxNormalisation._normalise_reference`
    for ``n`` independent coefficient vectors at once.

    The normalisation acts on a tiny vector (10-35 Fourier coefficients) once per
    learnt likelihood per update. With plain autograd every layer pays ~40 tiny
    ops forward+backward, all dispatch overhead. Here all likelihoods of a model
    that share a grid layout go through one node with a hand-derived backward.

    Row ``i`` is ``x_i`` (one irrepmap's ``fts_in``) with its own matrices
    ``A_i`` (main grid + identity grid) and ``Ainv_i``. With ``L = A x`` the
    logits on the main grid (``G`` points), ``m = max L``, ``p = softmax(L)``:

    * ``y = exp(L - m) / mean(exp(L - m)) = G p``, so
      ``dL = y * gy - p * <y, gy>`` with ``gy = Ainv^T g_out``.
    * ``z = log mean exp(L - m) + m``, so ``dL = g_z p`` (the ``m`` terms cancel
      exactly).
    * ``identity_val = L[e] - max(m, m_id)``: ``g_idv`` goes to the identity
      entry, and minus it to the maximiser(s), split exactly as autograd splits
      ``torch.max`` (evenly over ties) and ``torch.maximum`` (halves on a tie).
      Ties are the normal case at a uniform initialisation.

    Inputs are passed as separate tensors and every row gets its own outputs, so
    a row whose outputs are not used by the loss receives ``None`` and its
    parameter gets no gradient -- exactly as if it had been normalised on its own.
    (With a stacked input it would receive zeros, which sets ``.grad``, fires the
    irrepmap's dirty hook and moves stateful optimisers.)

    Returns ``(*out_rows, *z_rows, *idv_rows)``, each ``out_i`` of shape ``(Fo,)``
    and ``z_i``, ``idv_i`` 0-dim.
    """

    @staticmethod
    def forward(ctx, A_all, Ainv, n_grid: int, id_ind: int, *xs):
        with torch.autocast(device_type=A_all.device.type, enabled=False):
            return _BatchedFTSoftmaxFn._forward(ctx, A_all, Ainv, n_grid, id_ind, *xs)

    @staticmethod
    def _forward(ctx, A_all, Ainv, n_grid, id_ind, *xs):
        n = len(xs)
        X = torch.stack(xs).unsqueeze(-1)                       # (n, F, 1)
        L_all = torch.bmm(A_all, X).squeeze(-1)                 # (n, Gt)
        L = L_all[:, :n_grid]

        m = L.amax(dim=1, keepdim=True)
        e = torch.exp(L - m)
        s = e.mean(dim=1, keepdim=True)
        y = e / s
        z = torch.log(s) + m

        has_id = L_all.shape[1] > n_grid
        if has_id:
            m_id = L_all[:, n_grid:].amax(dim=1, keepdim=True)
            total_max = torch.maximum(m, m_id)
        else:
            m_id = m
            total_max = m

        idv = L[:, id_ind : id_ind + 1] - total_max
        out = torch.bmm(Ainv, y.unsqueeze(-1)).squeeze(-1)      # (n, Fo)

        ctx.save_for_backward(L_all, y, m, m_id, A_all, Ainv)
        ctx.n_grid, ctx.id_ind, ctx.has_id, ctx.n = n_grid, id_ind, has_id, n
        ctx.set_materialize_grads(False)
        # Independent tensors, not views of one output: fts_out becomes a registered
        # buffer of each irrepmap, and load_state_dict copies into buffers in place,
        # which autograd forbids for views returned by a multi-output Function.
        return (*(o.clone() for o in out.unbind(0)),
                *(t.clone() for t in z.view(n).unbind(0)),
                *(t.clone() for t in idv.view(n).unbind(0)))

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, *grads):
        with torch.autocast(device_type=ctx.saved_tensors[0].device.type, enabled=False):
            return _BatchedFTSoftmaxFn._backward(ctx, *grads)

    @staticmethod
    def _backward(ctx, *grads):
        L_all, y, m, m_id, A_all, Ainv = ctx.saved_tensors
        grads = [g.to(y.dtype) if g is not None and g.dtype != y.dtype else g for g in grads]
        G, n, idx = ctx.n_grid, ctx.n, ctx.id_ind
        g_outs, g_zs, g_idvs = grads[:n], grads[n : 2 * n], grads[2 * n :]
        used = [
            a is not None or b is not None or c is not None
            for a, b, c in zip(g_outs, g_zs, g_idvs)
        ]

        def stack(gs, shape):
            if all(g is None for g in gs):
                return None
            return torch.stack(
                [g if g is not None else y.new_zeros(shape) for g in gs]
            )

        g_out = stack(g_outs, (Ainv.shape[1],))
        g_z = stack(g_zs, ())
        g_idv = stack(g_idvs, ())

        p = y / G
        if g_out is not None:
            g_y = torch.bmm(g_out.unsqueeze(1), Ainv).squeeze(1)    # (n, G)
            yg = y * g_y
            g_main = yg - p * yg.sum(dim=1, keepdim=True)
        else:
            g_main = torch.zeros_like(y)
        if g_z is not None:
            g_main = g_main + g_z.unsqueeze(1) * p

        g_id_grid = None
        if g_idv is not None:
            g_idv = g_idv.unsqueeze(1)                               # (n, 1)
            g_main[:, idx : idx + 1] += g_idv
            if ctx.has_id:
                # torch.maximum's backward: all to the larger, half each on a tie
                w_main = torch.where(m == m_id, 0.5, (m > m_id).to(m.dtype))
                g_m = -g_idv * w_main
                g_mid = -g_idv * (1 - w_main)
                tie_id = (L_all[:, G:] == m_id).to(y.dtype)
                g_id_grid = tie_id * (g_mid / tie_id.sum(dim=1, keepdim=True))
            else:
                g_m = -g_idv
            # torch.max (full reduction): split evenly over the tied maxima
            tie = (L_all[:, :G] == m).to(y.dtype)
            g_main = g_main + tie * (g_m / tie.sum(dim=1, keepdim=True))

        if ctx.has_id:
            if g_id_grid is None:
                g_id_grid = L_all.new_zeros(n, L_all.shape[1] - G)
            g_L = torch.cat([g_main, g_id_grid], dim=1)
        else:
            g_L = g_main

        g_X = torch.bmm(g_L.unsqueeze(1), A_all).squeeze(1)        # (n, F)
        g_xs = [g_X[i] if used[i] else None for i in range(n)]
        return (None, None, None, None, *g_xs)


def normalise_batched(acts: List["FTSoftmaxNormalisation"], xs: List[torch.Tensor],
                      A_all: Optional[torch.Tensor] = None,
                      Ainv: Optional[torch.Tensor] = None) -> List[torch.Tensor]:
    """Normalise one coefficient vector per module in a single autograd node.

    All modules must share the grid layout (see :meth:`FTSoftmaxNormalisation.batch_key`).
    Sets ``z`` and ``identity_val`` on each module, as :meth:`~FTSoftmaxNormalisation.normalise`
    does, and returns the list of normalised vectors. ``A_all`` / ``Ainv`` may be
    passed pre-stacked to save the two ``torch.stack`` calls.
    """
    if A_all is None:
        A_all = torch.stack([a._stacked_A()[0] for a in acts])
    if Ainv is None:
        Ainv = torch.stack([a.Ainv for a in acts])
    a0 = acts[0]
    n = len(acts)
    # Always full precision, also under torch.autocast (which would otherwise run
    # the bmm's in fp16/bf16): identity_val is a cancellation L[e] - max(L) that the
    # alignment loss drives to zero, z feeds the KL terms through a log-sum-exp, and
    # the networks amplify a relative error in these coefficients ~1000x in their
    # gradients (benchmarks/README.md, "Precision"). It is a few dozen floats, so
    # fp32 costs nothing. Autocast is a thread-local state that also governs the
    # backward pass, so the Function disables it in both directions itself.
    xs = [x.to(A_all.dtype) for x in xs]
    res = cast(Tuple[torch.Tensor, ...],
               _BatchedFTSoftmaxFn.apply(A_all, Ainv, a0.A.shape[0], a0.identiy_ind, *xs))
    for i, act in enumerate(acts):
        act.z = res[n + i]
        act.identity_val = res[2 * n + i].view(1, 1)
    return list(res[:n])

def vallee_poussin_scales(out_irreps: List, sizes: List[int], kappa: int, n: int = 20001) -> np.ndarray:
    r"""Per-coefficient factors of the convolution with the de la Vallée Poussin kernel
    ``K(g) ∝ cos^{2 kappa}(θ(g)/2)`` on SO(3) (θ the rotation angle; zero on the reflection
    half of O(3)), normalised to mass 1.

    ``K`` is a non-negative class function, a polynomial of degree ``kappa`` in cos θ, so
    a combination of the characters up to frequency ``kappa``. Convolving with it
    multiplies each isotypic component of frequency ``l`` by
    ``σ_l = E_SO(3)[K χ_l] / (2l + 1)`` (independent of the basis of the irreps, and
    σ_l = 0 for l > kappa): a likelihood convolved with it stays non-negative, keeps
    mass 1 and is band-limited at ``kappa``. ``sizes`` are the irreps' dimensions
    (2l + 1); the result has one entry per Fourier coefficient (``size**2`` each).
    """
    theta = np.linspace(0.0, np.pi, n)
    w = (1 - np.cos(theta)) / np.pi                  # Haar density of the angle on SO(3)
    K = np.cos(theta / 2) ** (2 * kappa)
    K = K / np.trapz(K * w, theta)
    out = []
    for size in sizes:
        l = (size - 1) // 2
        with np.errstate(invalid="ignore", divide="ignore"):
            chi = np.where(theta > 0, np.sin((2 * l + 1) * theta / 2) / np.sin(np.maximum(theta, 1e-12) / 2), 2 * l + 1)
        out.append(np.full(size * size, np.trapz(K * chi * w, theta) / (2 * l + 1)))
    return np.concatenate(out)


class QuadratureNormalisation(torch.nn.Module):
    r"""Normalisation of a learnt likelihood on SO(3)/O(3) on a fine set of fixed
    Haar-distributed points, an alternative to :class:`FTSoftmaxNormalisation`
    (selected by ``escnn2.kernels.irreps_mapping.LIKELIHOOD``; benchmarks/README.md
    section 13). Interface used by ``IrrepsMapFourierBLact``: ``A``, ``z``,
    ``identity_val``, :meth:`normalise`.

    ``mode``:

    * ``"quadrature"`` -- ``λ = softmax(A x)`` as before, but evaluated on ``n`` fixed
      Haar points and projected onto the output band by least squares there (an
      almost exact orthogonal projection), then rescaled to mass exactly 1. Removes the
      aliasing of the coarse grid; the truncation at ``L_out`` remains.
    * ``"smoothed"`` -- as ``"quadrature"``, then convolved with the de la Vallée Poussin
      kernel of degree ``L_out`` (:func:`vallee_poussin_scales`): the likelihood the
      layer uses is non-negative, of mass 1 and exactly band-limited at ``L_out``,
      at the price of being smoother than ``λ``.
    * ``"square"`` -- ``x`` are the Fourier coefficients of a function ``f`` band-limited
      at ``L``, and ``λ = f² / E[f²]``: non-negative and band-limited at ``2L``, so
      represented exactly when ``L_out ≥ 2L`` (no softmax, nothing to truncate).
      ``x = e_0`` (the initialisation) is ``f ≡ 1``, the uniform likelihood.
    * ``"sos"`` -- a sum of squares, ``λ ∝ f² + Σ_k g_k²``, with ``f`` from ``x`` and the
      ``g_k`` from the extra parameter ``extra`` (``n_extra`` rows). Each ``g_k`` starts as the
      constant ``sos_init``: λ is then *exactly* uniform, and the gradient with respect to the
      non-constant coefficients of ``g_k`` (2 g_k Y) is not zero. (A small random start would
      leave λ almost but not exactly uniform when the layer is built, and
      ``SingleBlockBasisSampler.normalize`` then switches off every basis element whose norm
      is tiny instead of zero: the layer would stay equivariant for good.) On SO(3) a single
      square cannot represent every non-negative band-limited density; a sum of squares can
      represent more (on SO(2) one square already suffices, Fejér–Riesz).

    ``identity_val`` (for the alignment loss) compares the identity with the maximum
    over the points and a cluster around the identity: the logit difference for the
    softmax modes, ``log λ(e) - log max λ`` for ``"square"``. ``z`` is the log
    partition function of the softmax (unused by the quadrature KL).
    """

    def __init__(self, A_in: torch.Tensor, A_out: torch.Tensor, A_id: torch.Tensor,
                 A_e: torch.Tensor, mode: str, scales: Optional[np.ndarray] = None, n_extra: int = 0,
                 sos_init: float = 0.3):
        super().__init__()
        assert mode in ("quadrature", "smoothed", "square", "sos"), mode
        self.mode = mode
        dtype = torch.get_default_dtype()
        # A: the input basis at the points (logits for the softmax modes, f for "square")
        self.register_buffer("A", A_in.to(dtype))
        self.register_buffer("A_id", A_id.to(dtype))
        self.register_buffer("A_e", A_e.to(dtype).view(1, -1))
        P = torch.linalg.pinv(A_out.double()).to(dtype)        # (F_out, n): least squares on the points
        self.register_buffer("P", P)
        s = torch.ones(A_out.shape[1]) if scales is None else torch.as_tensor(scales)
        self.register_buffer("scales", s.to(dtype))
        if mode == "sos":
            extra = torch.zeros(n_extra, A_in.shape[1], dtype=dtype)
            extra[:, 0] = sos_init          # constant functions: λ exactly uniform at initialisation
            self.extra = torch.nn.Parameter(extra)

    def _squares(self, v: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        """f² (+ Σ g_k² for "sos") at the rows of A, with v = A @ x."""
        lam = v.square()
        if self.mode == "sos":
            lam = lam + (A @ self.extra.T.to(A.dtype)).square().sum(-1)
        return lam

    def normalise(self, x_hat: torch.Tensor) -> torch.Tensor:
        """``x_hat`` of shape (1, 1, F_in) -> normalised output coefficients (1, 1, F_out)."""
        with torch.autocast(device_type=x_hat.device.type, enabled=False):
            x = x_hat.reshape(-1).to(self.A.dtype)
            v = self.A @ x
            v_id = self.A_id @ x
            v_e = (self.A_e @ x).reshape(())
            if self.mode in ("square", "sos"):
                lam = self._squares(v, self.A)
                lam_e = self._squares(v_e.view(1), self.A_e).reshape(())
                peak = torch.maximum(lam.max(), self._squares(v_id, self.A_id).max())
                self.identity_val = (torch.log(lam_e + 1e-12) - torch.log(peak + 1e-12)).view(1, 1)
                self.z = torch.log(lam.mean())
            else:
                m = v.max()
                e = torch.exp(v - m)
                s = e.mean()
                lam = e / s
                self.z = torch.log(s) + m
                self.identity_val = (v_e - torch.maximum(m, v_id.max())).view(1, 1)
            out = self.P @ lam
            out = out / out[0]                      # mass exactly 1 (the trivial coefficient is the mean)
            out = out * self.scales
        return out.view(1, 1, -1)

    def log_density(self, x: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        """log λ at the rows of ``A`` (the input basis at some points), normalised over them."""
        v = A @ x.flatten().to(A.dtype)
        if self.mode in ("square", "sos"):
            p = self._squares(v, A) + 1e-12
            return torch.log(p / p.sum())
        return torch.log_softmax(v, 0)


def _build_kernel(G: Group, irrep: List[tuple]):
    kernel = []

    for irr in irrep:
        irr = G.irrep(*irr)

        c = int(irr.size // irr.sum_of_squares_constituents)
        k = irr(G.identity)[:, :c] * np.sqrt(irr.size)
        kernel.append(k.T.reshape(-1))

    kernel = np.concatenate(kernel)
    return kernel


def sampling_matrix_so3(G: Group, irreps: List, rotvecs: np.ndarray,
                        flips: Optional[np.ndarray] = None,
                        check: Optional[List[GroupElement]] = None) -> np.ndarray:
    r"""Rows ``rho(g) @ kernel`` of :class:`InvFourier`'s sampling matrix for many
    elements of SO(3) / O(3) at once, ``rho`` the band-limited spectral regular
    representation of ``irreps``.

    escnn evaluates a representation one element at a time in Python (Wigner-D via
    lie_learn, a scipy block-diagonal per element): ~1 ms per element, i.e. ~45 s for
    the 40k-element sphere grid of ``get_distribution``. Here every irrep ``psi`` is
    evaluated for all elements with one batched matrix exponential,

        psi(exp(v)) = expm(sum_k v_k J_k),   psi((f, v)) = psi((f, 0)) psi((0, v)),

    where ``v`` is the rotation vector (escnn's "EV" parametrisation) and the
    generators ``J_k`` are taken from escnn's own ``psi`` by a matrix logarithm at a
    small angle (exact, unlike a finite difference). The result is compared with the
    element-by-element escnn computation on ``check`` (a few grid elements); on any
    disagreement a ``ValueError`` is raised so the caller can fall back.

    Args:
        G: ``SO3`` or ``O3``
        irreps: irrep ids defining ``rho`` (as for :class:`InvFourier`)
        rotvecs: ``(N, 3)`` rotation vectors
        flips: ``(N,)`` 0/1 reflection flags, O(3) only
        check: grid elements, in the same order, to validate against
    """
    from scipy.linalg import logm

    is_o3 = isinstance(G, O3)
    rho = G.spectral_regular_representation(*irreps)
    kernel = _build_kernel(G, irreps).reshape(-1, 1)
    v_all = rho.change_of_basis_inv @ kernel          # kernel in the irreps basis
    rotvecs = np.asarray(rotvecs, dtype=np.float64)
    N = rotvecs.shape[0]
    flips = np.zeros(N, dtype=int) if flips is None else np.asarray(flips, dtype=int)
    rv = torch.from_numpy(rotvecs)

    def elem(f, v):
        return G.element((int(f), np.asarray(v)), param="EV") if is_o3 else G.element(np.asarray(v), param="EV")

    t = 0.1
    cache, blocks, pos = {}, [], 0
    for irr_id in rho.irreps:
        psi = G.irrep(*irr_id)
        d = psi.size
        if irr_id not in cache:
            J = []
            for k in range(3):
                e = np.zeros(3); e[k] = t
                Lk = logm(psi(elem(0, e)))
                J.append(np.real(Lk) / t)
            J = torch.from_numpy(np.stack(J))                       # (3, d, d)
            D = torch.linalg.matrix_exp(torch.einsum("nk,kij->nij", rv, J))   # (N, d, d)
            if is_o3 and flips.any():
                R = torch.from_numpy(psi(elem(1, np.zeros(3))))
                D = torch.where(torch.from_numpy(flips.astype(bool))[:, None, None], R @ D, D)
            cache[irr_id] = D
        vb = torch.from_numpy(v_all[pos:pos + d])                  # (d, 1)
        blocks.append((cache[irr_id] @ vb)[..., 0])                # (N, d)
        pos += d
    Y = torch.cat(blocks, dim=1).numpy()                           # (N, rho.size), irreps basis
    A = Y @ rho.change_of_basis.T                                  # rows (rho(g) @ kernel)^T

    if check:
        idx = np.linspace(0, N - 1, min(len(check), 24)).astype(int)
        ref = np.stack([(rho(check[i]) @ kernel)[:, 0] for i in idx])
        err = np.abs(A[idx] - ref).max() / max(np.abs(ref).max(), 1e-12)
        # The batched matrices agree with escnn to ~1e-12 given the same rotation
        # vectors; inputs that went through a parametrisation round trip near angle pi
        # can carry ~1e-7. Either is below the float32 the matrix is stored in, while a
        # structural mistake shows up as O(1).
        if not err < 1e-5:
            raise ValueError(f"batched sampling matrix disagrees with escnn (rel err {err:.1e})")
    return A


class InvFourier(EquivariantModule):
    """Samples fourier coefficients using Inverse Fourier transform.


    Args:
           gspace (GSpace):  the gspace describing the symmetries of the data. The Fourier transform is
                             performed over the group ```gspace.fibergroup```
           channels (int): number of independent fields in the input `FieldType`
           irreps (list): list of irreps' ids to construct the band-limited representation
           grid (List[GroupElement], default=None): Optional pre-determined grid of points on the group.
           *grid_args: parameters used to construct the discretization grid
           **grid_kwargs: keyword parameters used to construct the discretization grid
    """

    def __init__(
        self,
        gspace: GSpace,
        channels: int,
        irreps: List,
        grid: Optional[List[GroupElement]] = None,
        *grid_args,
        sampling_matrix: Optional[np.ndarray] = None,
        **grid_kwargs
    ):
        assert isinstance(gspace, GSpace)

        super(InvFourier, self).__init__()
        self.space = gspace

        G: Group = gspace.fibergroup

        self.rho = G.spectral_regular_representation(*irreps)

        self.in_type = FieldType(self.space, [self.rho] * channels)
        kernel = _build_kernel(G, irreps)
        assert kernel.shape[0] == self.rho.size
        kernel = kernel.reshape(-1, 1)
        if grid is None:
            try:
                grid = G.grid(*grid_args, **grid_kwargs)
            except (NotImplementedError, AssertionError):
                grid = G.elements
        if sampling_matrix is None:
            A = np.concatenate([self.rho(g) @ kernel for g in grid], axis=1).T
        else:
            # Precomputed rows rho(g) @ kernel for the grid (see sampling_matrix_so3).
            A = sampling_matrix
            assert A.shape == (len(grid), self.rho.size), (A.shape, len(grid), self.rho.size)
        self.register_buffer("A", torch.tensor(A, dtype=torch.get_default_dtype()))
        self.grid = grid

    def forward(self, input: GeometricTensor) -> torch.tensor:
        assert input.type == self.in_type

        shape = input.shape
        x_hat = input.tensor.view(
            shape[0], len(self.in_type), self.rho.size, *shape[2:]
        )
        x_hat = x_hat.to(self.A.dtype)
        x_hat = x_hat.to(self.A.device)
        x = torch.einsum("bcf...,gf->bcg...", x_hat, self.A)

        return x

    def evaluate_output_shape(self, input_shape: Tuple[int, ...]) -> Tuple[int, ...]:
        pass


class FTSoftmaxNormalisation(EquivariantModule):
    def __init__(
        self,
        gspace: GSpace,
        channels: int,
        irreps: List,
        *grid_args,
        out_irreps: List = None,
        use_identity_grid: bool = False,
        **grid_kwargs
    ):
        r"""

        Normalises the Fourier coefficients to likelihood distribution over the group under the Haar measure using a
        pointwise softmax normalisation.

        Applies a Inverse Fourier Transform to sample the input features, apply the sofmtax non-linearity in the
        group domain (Dirac-delta basis) and, finally, computes the Fourier Transform to obtain irreps coefficients.
        Also stores variables that are relevant for the computation of KL-divergence and alignment loss.

        .. warning::
            This operation is only *approximately* equivariant and its equivariance depends on the sampling grid and the
            non-linear activation used, as well as the original band-limitation of the input features.

        The same function is applied to every channel independently.
        By default, the input representation is preserved by this operation and, therefore, it equals the output
        representation.
        Optionally, the output can have a different band-limit by using the argument ``out_irreps``.

        The class first constructs a band-limited regular representation of ```gspace.fibergroup``` using
        :meth:`escnn.group.Group.spectral_regular_representation`.
        The band-limitation of this representation is specified by ```irreps``` which should be a list containing
        a list of ids identifying irreps of ```gspace.fibergroup``` (see :attr:`escnn.group.IrreducibleRepresentation.id`).
        This representation is used to define the input and output field types, each containing ```channels``` copies
        of a feature field transforming according to this representation.
        A feature vector transforming according to such representation is interpreted as a vector of coefficients
        parameterizing a function over the group using a band-limited Fourier basis.

        .. note::
            Instead of building the list ``irreps`` manually, most groups implement a method ``bl_irreps()`` which can be
            used to generate this list with through a simpler interface. Check each group's documentation.

        To approximate the Fourier transform, this module uses a finite number of samples from the group.
        The set of samples used is specified by the ```grid_args``` and ```grid_kwargs``` which are forwarded to
        the method :meth:`~escnn.group.Group.grid`.

        Args:
            gspace (GSpace):  the gspace describing the symmetries of the data. The Fourier transform is
                              performed over the group ```gspace.fibergroup```
            channels (int): number of independent fields in the input `FieldType`
            irreps (list): list of irreps' ids to construct the band-limited representation
            *grid_args: parameters used to construct the discretization grid
            out_irreps (list, optional): optionally, one can specify a different band-limiting in output
            use_identity_grid (bool, default=False): determines if an additional grid is sampled around the identity element
                                                to ensure a more stable alignment loss.
            **grid_kwargs: keyword parameters used to construct the discretization grid

        """

        assert isinstance(gspace, GSpace)

        super(FTSoftmaxNormalisation, self).__init__()

        self.space = gspace

        G: Group = gspace.fibergroup

        self.rho = G.spectral_regular_representation(*irreps)

        self.in_type = FieldType(self.space, [self.rho] * channels)

        if out_irreps is None:
            # the representation in input is preserved
            self.out_type = self.in_type
            self.rho_out = self.rho
        else:
            self.rho_out = G.spectral_regular_representation(*out_irreps, name=None)
            self.out_type = FieldType(self.space, [self.rho_out] * channels)

        self._function = self.softmax

        kernel = _build_kernel(G, irreps)
        assert kernel.shape[0] == self.rho.size
        kernel = kernel.reshape(-1, 1)

        try:
            grid = G.grid(*grid_args, **grid_kwargs)
        except NotImplementedError:
            grid = G.elements

        # Finds identity element, otherwise adds it to the grid.
        try:
            self.identiy_ind = grid.index(G.identity)
        except ValueError:
            grid = [G.identity] + grid
            self.identiy_ind = 0

        # Samples an additional grid around the identity.
        if use_identity_grid:
            if isinstance(G, (O3, SO3)):
                identity_Q = G.identity.to("Q")
                pre = None
                if isinstance(identity_Q, tuple):
                    pre, identity_Q = identity_Q
                quats = np.random.normal(0, 0.1, (100, 4)) + identity_Q
                quats /= np.linalg.norm(quats, axis=1)[:, None]
                identity_grid = [
                    G.element(quat, "Q") if pre is None else G.element((pre, quat), "Q")
                    for quat in quats
                ]
                self.identity_grid = identity_grid

                A_identity = np.concatenate(
                    [self.rho(g) @ kernel for g in identity_grid], axis=1
                ).T

                self.register_buffer(
                    "A_identity",
                    torch.tensor(A_identity, dtype=torch.get_default_dtype()),
                )
            elif isinstance(G, (SO2, O2)):
                angles = np.random.normal(0, 0.2, 100)
                self.identity_grid = [
                    (G.element(angle) if isinstance(G, SO2) else G.element((0, angle)))
                    for angle in angles
                ]

                A_identity = np.concatenate(
                    [self.rho(g) @ kernel for g in self.identity_grid], axis=1
                ).T

                self.register_buffer(
                    "A_identity",
                    torch.tensor(A_identity, dtype=torch.get_default_dtype()),
                )

        A = np.concatenate([self.rho(g) @ kernel for g in grid], axis=1).T

        if out_irreps is not None:
            _missing_input_irreps = list(set(irreps).difference(set(out_irreps)))
            rho_out_extended = G.spectral_regular_representation(
                *out_irreps, *_missing_input_irreps, name=None
            )
            kernel_out = _build_kernel(G, out_irreps + _missing_input_irreps)
            assert kernel_out.shape[0] == rho_out_extended.size

            kernel_out = kernel_out.reshape(-1, 1)

            A_out = np.concatenate(
                [rho_out_extended(g) @ kernel_out for g in grid], axis=1
            ).T
        else:
            A_out = A
            _missing_input_irreps = []
            rho_out_extended = self.rho_out

        eps = 1e-8
        Ainv = (
            np.linalg.inv(A_out.T @ A_out + eps * np.eye(rho_out_extended.size))
            @ A_out.T
        )

        if out_irreps is not None:
            Ainv = Ainv[: self.rho_out.size, :]

        self.register_buffer("A", torch.tensor(A, dtype=torch.get_default_dtype()))
        self.register_buffer(
            "Ainv", torch.tensor(Ainv, dtype=torch.get_default_dtype())
        )

    def update_identity_val(self, f: torch.Tensor, total_max: torch.Tensor):
        r"""Updates the deviation of the identity from the maximum likelihood
        (useful for shift/alignment error).

        Args:
            f (torch.Tensor): The sampled likelihood
            total_max (torch.tensor): the maximum likelihood"""
        # Index first, then subtract: shifting the whole grid only to keep one
        # element allocates and writes the full logits tensor for nothing.
        self.identity_val = f[:, :, self.identiy_ind] - total_max

    def softmax(self, logits: torch.Tensor, logits_max: torch.Tensor) -> torch.Tensor:
        r"""Applies softmax non-linearity on the logits to compute the true likelihood.
        Also saves the z-term for future KL-divergence computation.

        Args:
            logits (torch.Tensor): The logits obtained from the parameterised Fourier coefficients
            x_max (torch.Tensor):

        Returns
            f (torch.Tensor): Normalised likelihood distribution
        """
        logits_exp = torch.exp(logits)
        logits_exp_sum = torch.mean(logits_exp)
        f = logits_exp / logits_exp_sum
        self.z = torch.log(logits_exp_sum) + logits_max
        return f

    def _stacked_A(self) -> Tuple[torch.Tensor, int]:
        """``A`` and ``A_identity`` stacked into one matrix, so the two inverse
        Fourier transforms become a single contraction.

        Cached as a non-persistent buffer: it follows ``.to()`` like a buffer but
        stays out of ``state_dict``, so existing checkpoints still load.
        """
        if not hasattr(self, "A_identity"):
            return self.A, self.A.shape[0]
        # Rebuild when either source tensor was replaced (.to()) or modified in
        # place (load_state_dict copies a checkpoint's A_identity into the buffer).
        src = self.matrices_version()
        if getattr(self, "_A_stacked_src", None) != src:
            self.register_buffer(
                "A_stacked", torch.cat([self.A, self.A_identity], dim=0), persistent=False
            )
            self._A_stacked_src = src
        return self.A_stacked, self.A.shape[0]

    def matrices_version(self) -> tuple:
        """Changes whenever A, A_identity or Ainv is replaced or modified in place."""
        return tuple(
            (id(t), t._version)
            for t in (self.A, getattr(self, "A_identity", None), self.Ainv)
            if t is not None
        )

    def normalise(self, x_hat: torch.Tensor) -> torch.Tensor:
        r"""Tensor-level core of :meth:`forward`.

        Split out so that callers which already hold a plain tensor -- notably
        :class:`~escnn2.kernels.irreps_mapping.IrrepsMapFourierBLact`, which invokes
        this once per parameter update per layer -- can skip building and validating
        a GeometricTensor. Both entry points share this implementation so they
        cannot drift apart.

        Args:
            x_hat (torch.Tensor): unnormalised coefficients, shape
                ``(b, channels, rho.size, *spatial)``

        Returns:
            the normalised coefficients, shape ``(b, channels, rho_out.size, *spatial)``
        """
        # The fused node covers the single-vector case IrrepsMapFourierBLact uses;
        # batched / spatial inputs (the GeometricTensor path) keep plain autograd.
        if FUSE_NORMALISATION and x_hat.dim() == 3 and x_hat.shape[:2] == (1, 1):
            (y,) = normalise_batched([self], [x_hat.reshape(-1)])
            return y.view(1, 1, -1)
        # Kept out of autocast for the same reasons as normalise_batched.
        with torch.autocast(device_type=x_hat.device.type, enabled=False):
            return self._normalise_reference(x_hat.to(self.A.dtype))

    def batch_key(self) -> tuple:
        """Modules with equal keys can be normalised together by :func:`normalise_batched`."""
        A_all, n_grid = self._stacked_A()
        return (tuple(A_all.shape), tuple(self.Ainv.shape), n_grid, self.identiy_ind,
                A_all.device, A_all.dtype)

    def _normalise_reference(self, x_hat: torch.Tensor) -> torch.Tensor:
        """Plain-autograd definition of :meth:`normalise`; ``_BatchedFTSoftmaxFn`` must match it."""
        A_all, n_grid = self._stacked_A()

        # One contraction for the main grid and the identity grid together.
        logits_all = torch.einsum("bcf...,gf->bcg...", x_hat, A_all)
        logits = logits_all[:, :, :n_grid, ...]

        logits_max = torch.max(logits)
        # logits_max is already a 0-dim tensor; re-reducing it was a no-op.
        x_logits = logits - logits_max

        y = self.softmax(x_logits, logits_max)

        if logits_all.shape[2] > n_grid:
            # torch.maximum, not the builtin max(): comparing two 0-dim CUDA
            # tensors with Python's max() forces a device->host sync every
            # forward pass, stalling the pipeline to compute the same value.
            total_logits_max = torch.maximum(
                logits_max, torch.max(logits_all[:, :, n_grid:, ...])
            )
        else:
            total_logits_max = logits_max

        self.update_identity_val(logits, total_logits_max)

        return torch.einsum("bcg...,fg->bcf...", y, self.Ainv)

    def forward(self, input: GeometricTensor) -> GeometricTensor:
        r"""

        Applies the pointwise activation function on the input fields

        Args:
            input (GeometricTensor): the input feature map

        Returns:
            the resulting feature map after the non-linearities have been applied

        """

        assert input.type == self.in_type

        shape = input.shape
        x_hat = input.tensor.view(
            shape[0], len(self.in_type), self.rho.size, *shape[2:]
        )

        y_hat = self.normalise(x_hat)

        y_hat = y_hat.reshape(shape[0], self.out_type.size, *shape[2:])

        return GeometricTensor(y_hat, self.out_type, input.coords)

    def evaluate_output_shape(self, input_shape: Tuple[int, ...]) -> Tuple[int, ...]:
        assert len(input_shape) >= 2
        assert input_shape[1] == self.in_type.size

        b, c = input_shape[:2]
        spatial_shape = input_shape[2:]

        return (b, self.out_type.size, *spatial_shape)

    def check_equivariance(
        self, atol: float = 1e-5, rtol: float = 2e-2, assert_raise: bool = True
    ) -> List[Tuple[Any, float]]:
        c = self.in_type.size
        B = 128
        x = torch.randn(B, c, *[3] * self.space.dimensionality)

        # since we mostly use non-linearities like relu or elu, we make sure the average value of the features is
        # positive, such that, when we test inputs with only frequency 0 (or only low frequencies), the output is not
        # zero everywhere
        x = x.view(
            B, len(self.in_type), self.rho.size, *[3] * self.space.dimensionality
        )
        p = 0
        for irr in self.rho.irreps:
            irr = self.space.irrep(*irr)
            if irr.is_trivial():
                x[:, :, p] = x[:, :, p].abs()
            p += irr.size

        x = x.view(B, self.in_type.size, *[3] * self.space.dimensionality)

        errors = []

        # for el in self.space.testing_elements:
        for _ in range(100):
            el = self.space.fibergroup.sample()

            x1 = GeometricTensor(x.clone(), self.in_type)
            x2 = GeometricTensor(x.clone(), self.in_type).transform_fibers(el)

            out1 = self(x1).transform_fibers(el)
            out2 = self(x2)

            out1 = (
                out1.tensor.view(
                    B, len(self.out_type), self.rho_out.size, *out1.shape[2:]
                )
                .detach()
                .numpy()
            )
            out2 = (
                out2.tensor.view(
                    B, len(self.out_type), self.rho_out.size, *out2.shape[2:]
                )
                .detach()
                .numpy()
            )

            errs = np.linalg.norm(out1 - out2, axis=2).reshape(-1)
            errs[errs < atol] = 0.0
            norm = np.sqrt(
                np.linalg.norm(out1, axis=2).reshape(-1)
                * np.linalg.norm(out2, axis=2).reshape(-1)
            )

            relerr = errs / norm

            # print(el, errs.max(), errs.mean(), relerr.max(), relerr.min())

            if assert_raise:
                assert (
                    relerr.mean() + relerr.std() < rtol
                ), 'The error found during equivariance check with element "{}" is too high: max = {}, mean = {}, std ={}'.format(
                    el, relerr.max(), relerr.mean(), relerr.std()
                )

            # errors.append((el, errs.mean()))
            errors.append(relerr)

        # return errors
        return np.concatenate(errors).reshape(-1)
