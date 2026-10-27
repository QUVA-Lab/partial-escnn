r"""An Equiformer-v1-style transformer block on point clouds with an optionally learnable degree
of equivariance (Liao & Smidt, "Equiformer", ICLR 2023), built from escnn2's steerable layers.

:class:`EquiformerBlock` (pre-norm residual, on a fixed graph):

.. math::
    x \leftarrow x + \operatorname{Attn}(\operatorname{LN}(x)), \qquad
    x \leftarrow x + W_2\, \sigma(W_1 \operatorname{LN}(x))

* :class:`EquivariantLayerNorm`: Equiformer's layer norm -- per irrep type, the copies are divided
  by their joint RMS (the scalars are centred first) and scaled per copy (scalars also shifted).
* attention: :class:`R3PointAttention` with ``attention="mlp"`` (Equiformer's MLP attention: logits
  :math:`w_h^\top \operatorname{LeakyReLU}(k_e + q_i)` from invariant fields) or ``"dot"``.
* feed-forward: pointwise steerable linear maps (:class:`escnn2.linear.Linear`) around a gated
  non-linearity.

All steerable layers of a block share one ``layer_id``, i.e. one learnt likelihood: one degree of
equivariance per block. Deviations from Equiformer: gated non-linearities instead of its S^2
activation (a sampled pointwise non-linearity leaks equivariance, which would be mistaken for learnt
breaking; benchmarks/README.md section 10). Depthwise kernels (``depthwise=True``, default) follow
Equiformer's depthwise tensor products: per-field steerable kernels and steerable linear maps
(:class:`DepthwisePointKernel`); they also cut the kernel weights by the number of fields, which
matters for learnt equivariance (its basis has many more elements than the equivariant one).
"""

from typing import Optional

import numpy as np
import torch
from escnn import nn
from escnn.group import directsum
from escnn.nn import EquivariantModule, FieldType, GeometricTensor

from escnn2.linear import Linear

from .point_attention import R3PointAttention, point_type

__all__ = ["EquivariantLayerNorm", "EquiformerBlock"]


class EquivariantLayerNorm(EquivariantModule):
    def __init__(self, in_type: FieldType, eps: float = 1e-5):
        """Layer norm over the channels of one point, per irrep type (Equiformer): for each irrep
        type the ``n`` copies ``(n, d)`` are centred (scalars only), divided by their joint RMS and
        multiplied by a learnt per-copy scale (plus a per-copy shift for scalars). Equivariant: the
        RMS of copies of one irrep is invariant. Needs fields whose change of basis is the identity
        (direct sums of irreps)."""
        super().__init__()
        self.in_type = self.out_type = in_type
        self.eps = eps
        G = in_type.gspace.fibergroup
        groups = {}
        pos = 0
        for rep in in_type.representations:
            assert np.allclose(rep.change_of_basis, np.eye(rep.size)), \
                f"EquivariantLayerNorm needs fields that are direct sums of irreps ({rep.name})"
            for irr in rep.irreps:
                d = G.irrep(*irr).size
                groups.setdefault(irr, []).append(list(range(pos, pos + d)))
                pos += d
        self.irrep_ids = list(groups)
        self.trivial = [G.irrep(*i).is_trivial() for i in self.irrep_ids]
        for j, irr in enumerate(self.irrep_ids):
            self.register_buffer(f"idx_{j}", torch.tensor(groups[irr], dtype=torch.long), persistent=False)
            self.register_parameter(f"scale_{j}", torch.nn.Parameter(torch.ones(len(groups[irr]))))
            if self.trivial[j]:
                self.register_parameter(f"shift_{j}", torch.nn.Parameter(torch.zeros(len(groups[irr]))))

    def forward(self, x: GeometricTensor) -> GeometricTensor:
        assert x.type == self.in_type
        return GeometricTensor(self.normalise(x.tensor), self.out_type, coords=x.coords)

    def normalise(self, t: torch.Tensor) -> torch.Tensor:
        """The layer norm on a plain tensor ``(N, C, *spatial)``: per point (or grid position)."""
        out = torch.empty_like(t)
        ones = (1,) * (t.dim() - 2)
        for j in range(len(self.irrep_ids)):
            idx = getattr(self, f"idx_{j}")                       # (n, d)
            X = t[:, idx]                                         # (N, n, d, *spatial)
            if self.trivial[j]:
                X = X - X.mean(1, keepdim=True)
            rms = X.float().pow(2).mean((1, 2), keepdim=True).add(self.eps).sqrt().to(X.dtype)
            X = X / rms * getattr(self, f"scale_{j}").to(X.dtype).view(1, -1, 1, *ones)
            if self.trivial[j]:
                X = X + getattr(self, f"shift_{j}").to(X.dtype).view(1, -1, 1, *ones)
            out[:, idx.reshape(-1)] = X.reshape(X.shape[0], -1, *X.shape[3:])
        return out

    def evaluate_output_shape(self, input_shape):
        return input_shape


class EquiformerBlock(EquivariantModule):
    def __init__(self, in_type: FieldType, heads: int = 4, attention: str = "mlp", attn_dim: int = 8,
                 depthwise: bool = True, ffn_fields: Optional[int] = None, act_L: int = 1, layer_id: Optional[int] = None,
                 learnable_eq: bool = False, normalise_basis: bool = True, **conv_kwargs):
        """
        Args:
            in_type: the block's field type (input = output; direct sums of irreps)
            heads, attention, attn_dim: of the attention (:class:`R3PointAttention`)
            depthwise: depthwise steerable kernels plus linear maps in the attention (Equiformer's
                    depthwise tensor products); needs identical fields in ``in_type``
            ffn_fields: gated fields of the feed-forward's hidden layer (default: ``len(in_type)``)
            act_L: band limit of the hidden gated fields
            layer_id, learnable_eq, normalise_basis: shared by all steerable layers of the block
            conv_kwargs: further arguments of the attention's kernels (``rings``, ``sigma``,
                    ``frequencies_cutoff``, ``L``, ``L_out``, ...)
        """
        super().__init__()
        self.in_type = self.out_type = in_type
        G = in_type.gspace.fibergroup
        heads = heads if len(in_type) % heads == 0 else 1
        self.norm1 = EquivariantLayerNorm(in_type)
        self.attn = R3PointAttention(in_type, in_type, heads=heads, attention=attention, attn_dim=attn_dim,
                                     depthwise=depthwise, layer_id=layer_id, learnable_eq=learnable_eq, normalise_basis=normalise_basis,
                                     **conv_kwargs)
        lid = self.attn.layer_id
        mapping = {k: conv_kwargs[k] for k in ("L", "L_out") if k in conv_kwargs}
        irreps = G.bl_irreps(act_L)
        field = directsum([G.trivial_representation] * len(irreps) + [G.irrep(*i) for i in irreps])
        self.act = nn.GatedNonLinearityUniform(FieldType(in_type.gspace, [field] * (ffn_fields or len(in_type))))
        self.norm2 = EquivariantLayerNorm(in_type)
        self.ffn1 = Linear(point_type(in_type), point_type(self.act.in_type), learnable_eq=learnable_eq,
                           layer_id=lid, **mapping)
        self.ffn2 = Linear(point_type(self.act.out_type), point_type(in_type), learnable_eq=learnable_eq,
                           layer_id=lid, **mapping)
        self.layer_id = lid

    def forward(self, x: GeometricTensor, edge_index: torch.Tensor,
                edge_delta: Optional[torch.Tensor] = None) -> GeometricTensor:
        assert x.type == self.in_type
        a = self.attn(self.norm1(x), edge_index, edge_delta=edge_delta)
        h = GeometricTensor(x.tensor + a.tensor, self.in_type, coords=x.coords)
        z = self.ffn1(GeometricTensor(self.norm2(h).tensor, self.ffn1.in_type)).tensor
        z = self.act(GeometricTensor(z, self.act.in_type, coords=x.coords)).tensor
        f = self.ffn2(GeometricTensor(z, self.ffn2.in_type)).tensor
        return GeometricTensor(h.tensor + f, self.in_type, coords=x.coords)

    def evaluate_output_shape(self, input_shape):
        return input_shape
