r"""A patch-based steerable vision transformer with an optionally learnable degree of equivariance.

The image is cut into ``p x p`` patches by a steerable convolution with kernel size and stride ``p``
(:class:`escnn2.r2convolution.R2Conv`): every patch becomes one token made of steerable fields, on a
``T x T`` token grid. A symmetry of the image that maps the patch grid onto itself (90-degree rotations and
mirrors about the image centre, when ``T * p`` is the image size) permutes the tokens and transforms
their fields. :class:`SteerableViTBlock` (pre-norm residual, global attention between all tokens):

.. math::
    x \leftarrow x + W_O \operatorname{Attn}(\operatorname{LN}(x)), \qquad
    x \leftarrow x + W_2\, \sigma(W_1 \operatorname{LN}(x)), \\
    \operatorname{Attn}: \alpha^{(h)}_{ij} = \operatorname{softmax}_j\big(\langle q^{(h)}_i, k^{(h)}_j\rangle / \sqrt{d_h}
    + b_h(p_j - p_i)\big)

* query, key, value, output and feed-forward maps: pointwise steerable linear maps
  (:class:`escnn2.linear.Linear`) applied to every token; heads take whole fields, so the dot products
  are invariant;
* :class:`RelativePositionBias` :math:`b_h(\Delta)`: a steerable kernel from one scalar to ``heads``
  scalars over the relative token offsets (an :class:`R2Conv` filter on a ``(2T-1)^2`` grid). With fixed
  equivariance it is isotropic (a function of :math:`|\Delta|` only); with a learnt likelihood it can become
  direction-dependent, so the likelihood also sets how much the positional encoding breaks the symmetry;
* :class:`~escnn2.pointconv.equiformer.EquivariantLayerNorm` per token; gated non-linearity.

At uniform likelihoods every part is equivariant, so the network is exactly invariant to the grid's
symmetries. All maps of a block share one ``layer_id`` (one likelihood per block). As in
:mod:`escnn2.grid_equiformer`, :meth:`SteerableViTBlock.expand` builds every matrix and the bias (eager:
the likelihood's caches) and :meth:`SteerableViTBlock.core` is a pure tensor function, which
:meth:`SteerableViTBlock.compile_core` compiles. Attention runs on
``torch.nn.functional.scaled_dot_product_attention`` with the bias as an additive mask.
"""

from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from escnn import nn
from escnn.group import directsum
from escnn.nn import EquivariantModule, FieldType, GeometricTensor

from escnn2.linear import Linear
from escnn2.pointconv.equiformer import EquivariantLayerNorm
from escnn2.pointconv.point_attention import point_type
from escnn2.r2convolution import R2Conv

__all__ = ["RelativePositionBias", "SteerableViTBlock", "gated_field"]


def gated_field(G, act_L: int):
    """A gated field of ``G``: one gate per irrep up to band limit ``act_L`` (capped at what a finite
    cyclic or dihedral group has, so the trivial group gives a plain gated scalar), then the irreps."""
    if G.order() > 0:
        act_L = min(act_L, G.order() // (2 if G.name.startswith("C") else 4) if G.order() > 1 else 0)
    irreps = G.bl_irreps(act_L)
    return directsum([G.trivial_representation] * len(irreps) + [G.irrep(*i) for i in irreps])


def _expand(linear: Linear) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Matrix and bias of a steerable linear map (stored in eval mode)."""
    if not linear.training:
        return linear.matrix, linear.expanded_bias
    return linear.expand_parameters()


def _linear(W: torch.Tensor, b: Optional[torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    """``W (O, C)`` applied to the channels of ``x (B, C, N)``."""
    y = torch.einsum("oc,bcn->bon", W.to(x.dtype), x)
    return y if b is None else y + b.to(y.dtype)[None, :, None]


class RelativePositionBias(torch.nn.Module):
    def __init__(self, gspace, heads: int, tokens: int, n_rings: int = 6, max_freq: int = 4, **conv_kwargs):
        r"""Per-head additive attention bias :math:`b_h(p_j - p_i)` on a ``tokens x tokens`` grid: the filter
        of a steerable convolution from one trivial field to ``heads`` trivial fields with kernel size
        ``2 * tokens - 1``, read at every relative offset. Starts at zero (no positional preference).

        Args:
            gspace: the 2D gspace of the tokens
            heads: attention heads
            tokens: tokens per side ``T``
            n_rings, max_freq: radial rings (evenly spaced up to ``T - 1``) and maximum angular frequency of
                    the kernel basis
            conv_kwargs: ``learnable_eq``, ``layer_id``, ``L``, ``L_out``, ``normalise_basis``
        """
        super().__init__()
        T = tokens
        r = torch.linspace(0, T - 1, n_rings).tolist()
        sigma = 0.6 * (r[1] - r[0]) if n_rings > 1 else 0.6
        self.kernel = R2Conv(FieldType(gspace, [gspace.trivial_repr]), FieldType(gspace, [gspace.trivial_repr] * heads),
                             kernel_size=2 * T - 1, bias=False, rings=r, sigma=sigma,
                             frequencies_cutoff=lambda radius: max_freq, **conv_kwargs)
        with torch.no_grad():
            self.kernel.weights.zero_()
        self.layer_id = self.kernel.layer_id
        rows, cols = torch.meshgrid(torch.arange(T), torch.arange(T), indexing="ij")
        rows, cols = rows.flatten(), cols.flatten()
        dr = rows[None, :] - rows[:, None] + T - 1                                    # (N, N): p_j - p_i
        dc = cols[None, :] - cols[:, None] + T - 1
        self.register_buffer("index", (dr * (2 * T - 1) + dc).flatten(), persistent=False)
        self.heads, self.tokens = heads, T

    def filter(self) -> torch.Tensor:
        """The kernel ``(heads, 2T-1, 2T-1)``."""
        k = self.kernel
        Fk = k.filter if (not k.training and hasattr(k, "filter")) else k.expand_parameters()[0]
        return Fk[:, 0]

    def forward(self) -> torch.Tensor:
        """The bias ``(heads, N, N)``, ``N = T^2``."""
        N = self.tokens ** 2
        return self.filter().reshape(self.heads, -1)[:, self.index].view(self.heads, N, N)


class SteerableViTBlock(EquivariantModule):
    def __init__(self, in_type: FieldType, tokens: int, heads: int = 4, ffn_fields: Optional[int] = None,
                 act_L: int = 1, pos_rings: int = 6, pos_freq: int = 4, layer_id: Optional[int] = None,
                 learnable_eq: bool = False, normalise_basis: bool = True, **mapping_kwargs):
        """
        Args:
            in_type: the tokens' field type on the 2D gspace (input = output; identical fields, direct sums
                    of irreps; ``len(in_type)`` divisible by ``heads``)
            tokens: tokens per side ``T``
            heads: attention heads (each takes ``len(in_type) / heads`` whole fields)
            ffn_fields: gated fields of the feed-forward's hidden layer (default ``2 * len(in_type)``)
            act_L: band limit of the hidden gated fields
            pos_rings, pos_freq: basis of the relative position kernel (:class:`RelativePositionBias`)
            layer_id, learnable_eq, normalise_basis: shared by all steerable maps of the block
            mapping_kwargs: ``L``, ``L_out``
        """
        super().__init__()
        self.in_type = self.out_type = in_type
        gs = in_type.gspace
        assert gs.dimensionality == 2, "a 2D gspace"
        assert len(in_type) % heads == 0, f"{len(in_type)} fields cannot be split into {heads} heads"
        assert len({r.name for r in in_type.representations}) == 1, "identical fields (equal head widths)"
        self.heads, self.tokens = heads, tokens
        self.norm1 = EquivariantLayerNorm(in_type)
        self.norm2 = EquivariantLayerNorm(in_type)
        pt = point_type(in_type)
        lin = dict(learnable_eq=learnable_eq, normalise_basis=normalise_basis, **mapping_kwargs)
        self.pos = RelativePositionBias(gs, heads, tokens, pos_rings, pos_freq, layer_id=layer_id, **lin)
        lid = self.pos.layer_id
        self.query = Linear(pt, pt, bias=False, layer_id=lid, **lin)
        self.key = Linear(pt, pt, bias=False, layer_id=lid, **lin)
        self.value = Linear(pt, pt, layer_id=lid, **lin)
        self.proj = Linear(pt, pt, layer_id=lid, **lin)
        field = gated_field(gs.fibergroup, act_L)
        self.act = nn.GatedNonLinearityUniform(FieldType(gs, [field] * (ffn_fields or 2 * len(in_type))))
        self.ffn1 = Linear(pt, point_type(self.act.in_type), layer_id=lid, **lin)
        self.ffn2 = Linear(point_type(self.act.out_type), pt, layer_id=lid, **lin)
        self.layer_id = lid
        self._core = self.core

    def expand(self) -> Tuple[Optional[torch.Tensor], ...]:
        """Every matrix, bias and the position bias, built from the current parameters (eager)."""
        Wq, _ = _expand(self.query)
        Wk, _ = _expand(self.key)
        Wv, bv = _expand(self.value)
        Wo, bo = _expand(self.proj)
        W1, b1 = _expand(self.ffn1)
        W2, b2 = _expand(self.ffn2)
        return Wq, Wk, Wv, bv, Wo, bo, self.pos(), W1, b1, W2, b2

    def core(self, x: torch.Tensor, Wq: torch.Tensor, Wk: torch.Tensor, Wv: torch.Tensor, bv: Optional[torch.Tensor],
             Wo: torch.Tensor, bo: Optional[torch.Tensor], bias: torch.Tensor, W1: torch.Tensor, b1: Optional[torch.Tensor],
             W2: torch.Tensor, b2: Optional[torch.Tensor]) -> torch.Tensor:
        """The block on a plain tensor ``(B, C, T, T)`` given the expanded maps."""
        B, C = x.shape[:2]
        H = self.heads
        h = self.norm1.normalise(x).flatten(2)                                         # (B, C, N)

        def split(t):                                                                  # (B, C, N) -> (B, H, N, C/H)
            return t.view(B, H, C // H, -1).transpose(-1, -2)

        q, k, v = split(_linear(Wq, None, h)), split(_linear(Wk, None, h)), split(_linear(Wv, bv, h))
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype).unsqueeze(0))
        a = a.transpose(-1, -2).reshape(B, C, -1)
        x = x + _linear(Wo, bo, a).view_as(x)
        z = _linear(W1, b1, self.norm2.normalise(x).flatten(2)).view(B, -1, *x.shape[2:])
        z = self.act(GeometricTensor(z, self.act.in_type)).tensor.flatten(2)
        return x + _linear(W2, b2, z).view_as(x)

    def compile_core(self, **compile_kwargs) -> None:
        """Run :meth:`core` through ``torch.compile`` (the expansion stays eager)."""
        self._core = torch.compile(self.core, **compile_kwargs)

    def forward(self, x: GeometricTensor) -> GeometricTensor:
        assert x.type == self.in_type
        return GeometricTensor(self._core(x.tensor, *self.expand()), self.out_type)

    def evaluate_output_shape(self, input_shape: Tuple) -> Tuple:
        return input_shape
