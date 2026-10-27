r"""Factorised message passing for steerable point convolutions.

A steerable point convolution sums, over the edges :math:`e = (j \to i)` into each
node, the filter evaluated at the edge offset times the source feature:

.. math::  y_i = \operatorname{aggr}_{e \to i}\, K(\delta_e)\, x_{j_e}

The filter is ``K(δ) = Σ_h Y_h(δ) D_h`` (see ``BlocksBasisSampler.expand_on_probe``),
with ``Y (E, H')`` the harmonics at the edge offsets and ``D (H', O, I)`` independent of
the points. escnn evaluates the full basis for every edge (``E × O × I × K`` values),
which for a learnable degree of equivariance -- ~50× more basis elements than the
equivariant basis -- does not fit in memory. Here the per-edge filters are never
formed; one of two association orders is used:

* **A** (transform first, for ``O ≲ I``):
  ``Z = x @ D`` (``N_in × H'O``), then ``y = S @ Z`` with the sparse
  ``S[i, j·H' + h] = Σ_{e: j→i} w_e Y[e, h]``.
* **B** (aggregate first, for ``I < O``):
  ``P[e] = Y[e] ⊗ x[j_e]`` (``E × H'I``), ``A = S_e @ P`` with the sparse
  ``S_e[i, e] = w_e``, then ``y = A @ D`` (``N_out × H'I`` times ``H'I × O``).

``w_e = 1 / deg(i)`` for ``aggr="mean"`` (escnn's choice; nodes without incoming
edges get 0, as in PyTorch Geometric) and 1 for ``"add"``.
"""

import warnings
from typing import Optional

import torch

__all__ = ["factorised_messages", "edge_messages", "FACTORISED_PATH"]

# Force an association order ("A" / "B") for testing; None chooses by cost.
FACTORISED_PATH: Optional[str] = None


def _edge_weights(dst: torch.Tensor, n_out: int, aggr: str, dtype) -> Optional[torch.Tensor]:
    if aggr == "add":
        return None
    if aggr == "mean":
        deg = torch.bincount(dst, minlength=n_out).clamp_(min=1)
        return (1.0 / deg.to(dtype))[dst]
    raise ValueError(f"aggregation {aggr!r} not supported by the factorised path")


def _csr(crow: torch.Tensor, col: torch.Tensor, val: torch.Tensor, shape) -> torch.Tensor:
    with warnings.catch_warnings():
        # "Sparse CSR tensor support is in beta state": the only operation used is
        # torch.sparse.mm(csr, dense) with autograd w.r.t. the dense operand.
        warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta")
        return torch.sparse_csr_tensor(crow, col, val, size=shape)


def _row_pointer(rows_sorted: torch.Tensor, n_rows: int, per_entry: int = 1) -> torch.Tensor:
    counts = torch.bincount(rows_sorted, minlength=n_rows) * per_entry
    crow = torch.zeros(n_rows + 1, dtype=torch.int64, device=rows_sorted.device)
    torch.cumsum(counts, 0, out=crow[1:])
    return crow


@torch.compiler.disable  # sparse CSR products: run eagerly under torch.compile


def factorised_messages(x: torch.Tensor, Y: torch.Tensor, D: torch.Tensor,
                        src: torch.Tensor, dst: torch.Tensor, n_out: int,
                        aggr: str = "mean") -> torch.Tensor:
    """Aggregated messages ``(n_out, O)`` of a steerable point convolution.

    Args:
        x: source node features, ``(N_in, I)``
        Y: harmonics at the edge offsets, ``(E, H')``; constant (no gradient)
        D: filter on the harmonic probe, ``(H', O, I)``
        src, dst: source / target node of every edge, ``(E,)``
        n_out: number of target nodes
        aggr: ``"mean"`` or ``"add"``
    """
    E, Hp = Y.shape
    _, O, I = D.shape
    n_in = x.shape[0]
    if E == 0:
        return x.new_zeros(n_out, O)
    w = _edge_weights(dst, n_out, aggr, torch.float32)
    Yw = Y if w is None else Y * w[:, None]

    path = FACTORISED_PATH
    if path is None:
        cost_a = n_in * I * Hp * O + E * Hp * O
        cost_b = 2 * E * Hp * I + n_out * Hp * I * O
        path = "A" if cost_a <= cost_b else "B"

    if path == "A":
        # Z[j, h, o] = sum_i D[h, o, i] x[j, i]
        Z = (x @ D.permute(2, 0, 1).reshape(I, Hp * O)).view(n_in * Hp, O)
        # S[i, j*H' + h] = sum over edges j -> i of w_e Y[e, h]. Duplicate edges are
        # merged first: a CSR row must not repeat a column.
        key = dst * n_in + src
        uniq, inv = torch.unique(key, sorted=True, return_inverse=True)
        Yu = torch.zeros(uniq.shape[0], Hp, dtype=Yw.dtype, device=Yw.device).index_add_(0, inv, Yw)
        u_dst, u_src = uniq // n_in, uniq % n_in
        crow = _row_pointer(u_dst, n_out, Hp)
        col = (u_src[:, None] * Hp + torch.arange(Hp, device=x.device)).reshape(-1)
        S = _csr(crow, col, Yu.reshape(-1).to(Z.dtype), (n_out, n_in * Hp))
        return torch.sparse.mm(S, Z)

    # path B. P[e, h, i] = Y[e, h] x[src_e, i]
    P = (Y.to(x.dtype)[:, :, None] * x[src][:, None, :]).reshape(E, Hp * I)
    order = torch.argsort(dst, stable=True)
    crow = _row_pointer(dst[order], n_out)
    val = torch.ones(E, dtype=P.dtype, device=x.device) if w is None else w[order].to(P.dtype)
    S = _csr(crow, order, val, (n_out, E))
    A = torch.sparse.mm(S, P)                                         # (n_out, H'I)
    return A @ D.permute(0, 2, 1).reshape(Hp * I, O)


@torch.compiler.disable  # sparse CSR products: run eagerly under torch.compile


def edge_messages(x: torch.Tensor, Y: torch.Tensor, D: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    """Per-edge messages ``(E, O)``, ``K(δ_e) x[src_e]``, without forming per-edge filters:
    ``S @ Z`` with ``Z = x @ D`` (``N_in × H'O``) and the sparse ``S[e, src_e·H' + h] = Y[e, h]``
    (one row per edge). For layers that weight every message before aggregating it, such as
    attention; memory ``O(E·H' + E·O)``.

    Args:
        x: source node features, ``(N_in, I)``
        Y: harmonics at the edge offsets, ``(E, H')``; constant (no gradient)
        D: filter on the harmonic probe, ``(H', O, I)``
        src: source node of every edge, ``(E,)``
    """
    E, Hp = Y.shape
    _, O, I = D.shape
    n_in = x.shape[0]
    if E == 0:
        return x.new_zeros(0, O)
    Z = (x @ D.permute(2, 0, 1).reshape(I, Hp * O)).view(n_in * Hp, O)
    crow = torch.arange(0, (E + 1) * Hp, Hp, dtype=torch.int64, device=x.device)
    col = (src[:, None] * Hp + torch.arange(Hp, device=x.device)).reshape(-1)
    S = _csr(crow, col, Y.reshape(-1).to(Z.dtype), (E, n_in * Hp))
    return torch.sparse.mm(S, Z)
