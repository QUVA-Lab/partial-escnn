"""Compact steerable networks on 2D / 3D grids whose layers are either steerable convolutions or
steerable local self-attention (:mod:`escnn2.grid_attention`), with an optionally learnable
degree of equivariance: a like-for-like comparison of the two layer kinds.

:class:`SteerableGridNet`: per stage, a layer (``layer="conv"`` or ``"attention"``), IID batch
norm and a gated non-linearity (exactly equivariant) -- with ``layer="equiformer"`` an attention
layer followed by ``blocks`` Equiformer-style blocks (:mod:`escnn2.grid_equiformer`) --,
antialiased average pooling between stages; then a convolution to invariant (trivial) fields, a global spatial mean and an MLP.
Layer ids are consecutive plus ``100 * iteration`` (as networks_cnn), so the KL regulariser
pairs neighbouring layers and repeated runs in one process do not share likelihoods.
"""

from typing import Optional

import torch
from escnn import nn
from escnn.group import directsum
from escnn.nn import FieldType, GeometricTensor

from escnn2 import gspaces
from escnn2.grid_attention import GridAttention, R2Attention, R3Attention
from escnn2.grid_equiformer import GridEquiformerBlock
from escnn2.r2convolution import R2Conv
from escnn2.r3convolution import R3Conv

__all__ = ["SteerableGridNet"]

GSPACES = {
    (2, "O2"): lambda: gspaces.flipRot2dOnR2(-1),
    (2, "SO2"): lambda: gspaces.rot2dOnR2(-1),
    (3, "O3"): gspaces.flipRot3dOnR3,
    (3, "SO3"): gspaces.rot3dOnR3,
}


class SteerableGridNet(torch.nn.Module):
    def __init__(self, dim: int = 2, group: str = "O2", n_classes: int = 10, in_channels: int = 1,
                 channels: int = 8, stages: int = 3, layer: str = "conv", heads: int = 4, kernel_size: int = 3,
                 act_L: int = 1, final_channels: int = 64, learn_eq: bool = False, one_eq: bool = False,
                 L_in: int = 2, L_out: int = 4, normalise_basis: bool = True, iteration: int = 0,
                 dropout: float = 0.3, checkpoint: bool = True, blocks: int = 1, attention_form: str = "input"):
        """
        Args:
            dim: 2 (images) or 3 (volumes)
            group: "O2" / "SO2" (2D) or "O3" / "SO3" (3D)
            n_classes: outputs
            in_channels: scalar input channels
            channels: fields after the first stage (doubled per stage)
            stages: number of stages (pooling by 2 between them)
            layer: "conv", "attention" (every stage) or "equiformer" (attention plus ``blocks``
                    Equiformer-style blocks per stage)
            heads: attention heads (1 where a stage's fields do not divide)
            kernel_size: filter size of the convolutions / attention window
            act_L: band limit of the gated non-linearities' fields
            final_channels: invariant channels before the MLP head
            learn_eq, one_eq, L_in, L_out, normalise_basis, iteration: as for networks_cnn
            dropout: in the head
            checkpoint: recompute attention in the backward pass (memory)
            blocks: Equiformer blocks per stage (``layer="equiformer"``)
            attention_form: how the attention layers contract their filters ("keys", "input", "auto";
                    escnn2.grid_attention.GridAttention)
        """
        super().__init__()
        assert layer in ("conv", "attention", "equiformer"), layer
        self.dim = dim
        self.gspace = GSPACES[(dim, group)]()
        self.conv_cls = R2Conv if dim == 2 else R3Conv
        self.attn_cls = R2Attention if dim == 2 else R3Attention
        self.layer_kind, self.heads, self.k, self.act_L = layer, heads, kernel_size, act_L
        self.checkpoint = checkpoint
        self.attention_form = attention_form
        self._layer = 0
        one = bool(one_eq)
        self._id = lambda i: i * (not one) + 100 * iteration  # noqa: E731
        self._kw = dict(learnable_eq=learn_eq, normalise_basis=normalise_basis, L=L_in, L_out=L_out)
        self.in_type = FieldType(self.gspace, [self.gspace.trivial_repr] * in_channels)
        bn = nn.IIDBatchNorm2d if dim == 2 else nn.IIDBatchNorm3d
        pool = nn.PointwiseAvgPoolAntialiased2D if dim == 2 else nn.PointwiseAvgPoolAntialiased3D
        n_blocks = blocks if layer == "equiformer" else 0
        blocks, t = [], self.in_type
        for s in range(stages):
            act = self.activation(channels * 2 ** s)
            mods = [self.make_layer(t, act.in_type), bn(act.in_type), act]
            mods += [self.transformer_block(act.out_type) for _ in range(n_blocks)]
            if s < stages - 1:
                mods.append(pool(act.out_type, sigma=0.6, stride=2))
            blocks.append(nn.SequentialModule(*mods))
            t = blocks[-1].out_type
        self.blocks = nn.SequentialModule(*blocks)
        self.out_type = FieldType(self.gspace, [self.gspace.trivial_repr] * final_channels)
        self.final = self.conv_cls(t, self.out_type, kernel_size, padding=kernel_size // 2,
                                   layer_id=self._next_id(), **self._kw)
        self.head = torch.nn.Sequential(torch.nn.Linear(final_channels, 128), torch.nn.BatchNorm1d(128),
                                        torch.nn.ReLU(), torch.nn.Dropout(dropout), torch.nn.Linear(128, n_classes))
        # attributes the training scripts read (run names, per-module equivariance logging)
        self.network_name = f"SteerableGrid{layer.capitalize()}{dim}D-{group}"
        self.layers_eq = [list(self.blocks)]

    def _next_id(self) -> int:
        i = self._id(self._layer)
        self._layer += 1
        return i

    def make_layer(self, in_type: FieldType, out_type: FieldType) -> nn.EquivariantModule:
        if self.layer_kind == "conv":
            return self.conv_cls(in_type, out_type, self.k, padding=self.k // 2, layer_id=self._next_id(), **self._kw)
        heads = self.heads if len(out_type) % self.heads == 0 else 1
        return self.attn_cls(in_type, out_type, kernel_size=self.k, heads=heads, checkpoint=self.checkpoint, form=self.attention_form,
                             layer_id=self._next_id(), **self._kw)

    def transformer_block(self, t: FieldType) -> GridEquiformerBlock:
        """An Equiformer-style block on a stage's output (``layer="equiformer"``), next layer id."""
        return GridEquiformerBlock(t, kernel_size=self.k, heads=self.heads, act_L=self.act_L, checkpoint=self.checkpoint,
                                   attention_form=self.attention_form,
                                   layer_id=self._next_id(), **self._kw)

    def compile_cores(self, **compile_kwargs) -> None:
        """``torch.compile`` the core of every attention layer and Equiformer block (regional
        compilation: the filter expansion, convolutions, batch norms and pooling stay eager)."""
        for m in self.modules():
            if isinstance(m, GridEquiformerBlock):
                m.compile_core(**compile_kwargs)
            elif isinstance(m, GridAttention) and not any(m is b.attn for b in self.modules()
                                                          if isinstance(b, GridEquiformerBlock)):
                m.compile_core(**compile_kwargs)

    def activation(self, c: int) -> nn.EquivariantModule:
        """``c`` fields of the irreps up to ``act_L``, each times a sigmoid of its own gate."""
        G = self.gspace.fibergroup
        irreps = G.bl_irreps(self.act_L)
        field = directsum([G.trivial_representation] * len(irreps) + [G.irrep(*i) for i in irreps])
        return nn.GatedNonLinearityUniform(FieldType(self.gspace, [field] * c))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x``: ``(B, in_channels, *spatial)``; returns ``(B, n_classes)``."""
        h = self.final(self.blocks(GeometricTensor(x, self.in_type))).tensor
        return self.head(h.flatten(2).mean(-1))
