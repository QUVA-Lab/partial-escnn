r"""An Equiformer-style transformer block on 2D / 3D grids with an optionally learnable degree of
equivariance: the grid counterpart of :class:`escnn2.pointconv.equiformer.EquiformerBlock`.

:class:`GridEquiformerBlock` (pre-norm residual):

.. math::
    x \leftarrow x + \operatorname{Attn}(\operatorname{LN}(x)), \qquad
    x \leftarrow x + W_2\, \sigma(W_1 \operatorname{LN}(x))

* :class:`~escnn2.pointconv.equiformer.EquivariantLayerNorm` per grid position;
* attention: the steerable local self-attention of :mod:`escnn2.grid_attention` (dot product,
  ``k^d`` window);
* feed-forward: pointwise steerable linear maps (:class:`escnn2.linear.Linear`, applied at every
  position) around a gated non-linearity.

All steerable layers of a block share one ``layer_id``: one learnt likelihood per block.

The block is split for ``torch.compile``: :meth:`GridEquiformerBlock.expand` builds every filter
and matrix from the weights (and, when learnt, the likelihood: caches, refresh flags, the fused
basis maps -- Python-side state the compiler cannot trace without graph breaks), and
:meth:`GridEquiformerBlock.core` is a pure tensor function of the input and those filters, with
fixed shapes. :meth:`GridEquiformerBlock.compile_core` compiles only the latter.
"""

from typing import Optional, Tuple

import torch
from escnn import nn
from escnn.group import directsum
from escnn.nn import EquivariantModule, FieldType, GeometricTensor

from escnn2.grid_attention import GridAttention
from escnn2.linear import Linear
from escnn2.pointconv.equiformer import EquivariantLayerNorm
from escnn2.pointconv.point_attention import point_type
from escnn2.r2convolution import R2Conv
from escnn2.r3convolution import R3Conv

__all__ = ["GridEquiformerBlock"]


def _expand(linear: Linear) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Matrix and bias of a steerable linear map (stored in eval mode)."""
    if not linear.training:
        return linear.matrix, linear.expanded_bias
    return linear.expand_parameters()


class GridEquiformerBlock(EquivariantModule):
    def __init__(self, in_type: FieldType, kernel_size: int = 3, heads: int = 4, ffn_fields: Optional[int] = None,
                 act_L: int = 1, checkpoint: bool = False, attention_form: str = "input", layer_id: Optional[int] = None,
                 learnable_eq: bool = False, normalise_basis: bool = True, **conv_kwargs):
        """
        Args:
            in_type: the block's field type (input = output; direct sums of irreps) on a 2D or 3D grid
            kernel_size: attention window ``k`` (odd)
            heads: attention heads (1 where the fields do not divide)
            ffn_fields: gated fields of the feed-forward's hidden layer (default: ``len(in_type)``)
            act_L: band limit of the hidden gated fields
            checkpoint: recompute the attention in the backward pass (memory)
            attention_form: the attention's ``form`` ("keys", "input", "auto"; :class:`GridAttention`)
            layer_id, learnable_eq, normalise_basis: shared by all steerable layers of the block
            conv_kwargs: further arguments of the attention's filters (``L``, ``L_out``, ...)
        """
        super().__init__()
        self.in_type = self.out_type = in_type
        dim = in_type.gspace.dimensionality
        assert dim in (2, 3), f"grids of dimension 2 or 3, not {dim}"
        G = in_type.gspace.fibergroup
        heads = heads if len(in_type) % heads == 0 else 1
        self.norm1 = EquivariantLayerNorm(in_type)
        self.attn = GridAttention(R2Conv if dim == 2 else R3Conv, in_type, in_type, kernel_size, heads=heads,
                                  checkpoint=checkpoint, form=attention_form, layer_id=layer_id, learnable_eq=learnable_eq,
                                  normalise_basis=normalise_basis, **conv_kwargs)
        lid = self.attn.layer_id
        mapping = {k: conv_kwargs[k] for k in ("L", "L_out") if k in conv_kwargs}
        irreps = G.bl_irreps(act_L)
        field = directsum([G.trivial_representation] * len(irreps) + [G.irrep(*i) for i in irreps])
        self.act = nn.GatedNonLinearityUniform(FieldType(in_type.gspace, [field] * (ffn_fields or len(in_type))))
        self.norm2 = EquivariantLayerNorm(in_type)
        self.ffn1 = Linear(point_type(in_type), point_type(self.act.in_type), learnable_eq=learnable_eq,
                           layer_id=lid, normalise_basis=normalise_basis, **mapping)
        self.ffn2 = Linear(point_type(self.act.out_type), point_type(in_type), learnable_eq=learnable_eq,
                           layer_id=lid, normalise_basis=normalise_basis, **mapping)
        self.layer_id = lid
        self._core = self.core

    def expand(self) -> Tuple[Optional[torch.Tensor], ...]:
        """Every filter, matrix and bias the block uses, built from the current parameters (eager)."""
        W1, b1 = _expand(self.ffn1)
        W2, b2 = _expand(self.ffn2)
        return self.attn.expand() + (W1, b1, W2, b2)

    def core(self, x: torch.Tensor, Fq: torch.Tensor, Fk: torch.Tensor, Fv: torch.Tensor, bv: Optional[torch.Tensor],
             W1: torch.Tensor, b1: Optional[torch.Tensor], W2: torch.Tensor, b2: Optional[torch.Tensor]) -> torch.Tensor:
        """The block on a plain tensor ``(B, C, *spatial)`` given the expanded filters."""
        ones = (1,) * (x.dim() - 2)
        x = x + self.attn.core(self.norm1.normalise(x), Fq, Fk, Fv, bv)
        z = torch.einsum("oi,bi...->bo...", W1.to(x.dtype), self.norm2.normalise(x))
        if b1 is not None:
            z = z + b1.view(1, -1, *ones).to(z.dtype)
        z = self.act(GeometricTensor(z, self.act.in_type)).tensor
        f = torch.einsum("oi,bi...->bo...", W2.to(z.dtype), z)
        if b2 is not None:
            f = f + b2.view(1, -1, *ones).to(f.dtype)
        return x + f

    def compile_core(self, **compile_kwargs) -> None:
        """Run :meth:`core` through ``torch.compile`` (the filter expansion stays eager)."""
        self._core = torch.compile(self.core, **compile_kwargs)

    def forward(self, x: GeometricTensor) -> GeometricTensor:
        assert x.type == self.in_type
        return GeometricTensor(self._core(x.tensor, *self.expand()), self.out_type)

    def evaluate_output_shape(self, input_shape: Tuple) -> Tuple:
        return input_shape
