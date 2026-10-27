"""A patch-based steerable vision transformer (escnn2.vit) with an optionally learnable degree of
equivariance.

:class:`SteerableViT`: a steerable patch embedding (convolution with kernel size = stride = ``patch``,
IID batch norm, gated non-linearity) onto a ``T x T`` token grid, ``depth`` :class:`SteerableViTBlock` s
with global attention and a relative position bias, a final layer norm, a pointwise steerable map to
invariant fields, the mean over tokens and an MLP head. Layer ids: the embedding, then one per block, then
the invariant map, consecutive plus ``100 * iteration`` (as networks_cnn), so the KL regulariser pairs
neighbouring layers and repeated runs in one process do not share likelihoods.

Exactly invariant (at uniform likelihoods) to the symmetries of the token grid: 90-degree rotations and
mirrors (for groups that contain them) when ``image_size`` is a multiple of ``patch``.
"""

from typing import Optional

import torch
from escnn import nn
from escnn.nn import FieldType, GeometricTensor

from escnn2 import gspaces
from escnn2.linear import Linear
from escnn2.pointconv.equiformer import EquivariantLayerNorm
from escnn2.pointconv.point_attention import point_type
from escnn2.r2convolution import R2Conv
from escnn2.vit import SteerableViTBlock, gated_field

__all__ = ["SteerableViT", "GSPACES"]

GSPACES = {
    "O2": lambda: gspaces.flipRot2dOnR2(-1),
    "SO2": lambda: gspaces.rot2dOnR2(-1),
    "D8": lambda: gspaces.flipRot2dOnR2(8),
    "C8": lambda: gspaces.rot2dOnR2(8),
    "D4": lambda: gspaces.flipRot2dOnR2(4),
    "C4": lambda: gspaces.rot2dOnR2(4),
    "trivial": lambda: gspaces.rot2dOnR2(1),
}


class SteerableViT(torch.nn.Module):
    def __init__(self, group: str = "O2", n_classes: int = 10, in_channels: int = 3, image_size: int = 128,
                 patch: int = 8, fields: int = 16, depth: int = 6, heads: int = 4, act_L: int = 1,
                 final_channels: int = 64, learn_eq: bool = False, one_eq: bool = False, L_in: int = 2, L_out: int = 4,
                 normalise_basis: bool = True, iteration: int = 0, dropout: float = 0.1, pos_rings: int = 6,
                 pos_freq: int = 4):
        """
        Args:
            group: "O2", "SO2", "D8", "C8", "D4", "C4" or "trivial" (a plain ViT with the same structure)
            n_classes: outputs
            in_channels: scalar input channels (3 for RGB)
            image_size, patch: input size and patch size (``image_size`` divisible by ``patch``)
            fields: fields per token (each a direct sum of the irreps up to ``act_L``)
            depth, heads: transformer blocks and attention heads
            act_L: band limit of the token fields and the gated non-linearities
            final_channels: invariant channels before the MLP head
            learn_eq, one_eq, L_in, L_out, normalise_basis, iteration: as for networks_cnn
            dropout: in the head
            pos_rings, pos_freq: basis of the relative position bias
        """
        super().__init__()
        assert image_size % patch == 0, "image_size must be a multiple of patch"
        self.gspace = GSPACES[group]()
        self.tokens = image_size // patch
        one = bool(one_eq)
        self._id = lambda i: i * (not one) + 100 * iteration  # noqa: E731
        kw = dict(learnable_eq=learn_eq, normalise_basis=normalise_basis, L=L_in, L_out=L_out)
        gated = gated_field(self.gspace.fibergroup, act_L)
        self.in_type = FieldType(self.gspace, [self.gspace.trivial_repr] * in_channels)
        act = nn.GatedNonLinearityUniform(FieldType(self.gspace, [gated] * fields))
        self.embed = nn.SequentialModule(
            R2Conv(self.in_type, act.in_type, kernel_size=patch, stride=patch, layer_id=self._id(0), **kw),
            nn.IIDBatchNorm2d(act.in_type), act)
        t = act.out_type
        self.blocks = nn.SequentialModule(*[
            SteerableViTBlock(t, self.tokens, heads=heads, act_L=act_L, pos_rings=pos_rings, pos_freq=pos_freq,
                              layer_id=self._id(1 + i), **kw) for i in range(depth)])
        self.norm = EquivariantLayerNorm(t)
        self.to_invariant = Linear(point_type(t), point_type(FieldType(self.gspace, [self.gspace.trivial_repr] * final_channels)),
                                   layer_id=self._id(1 + depth), **kw)
        self.head = torch.nn.Sequential(torch.nn.LayerNorm(final_channels), torch.nn.Linear(final_channels, 128),
                                        torch.nn.GELU(), torch.nn.Dropout(dropout), torch.nn.Linear(128, n_classes))
        # attributes the training scripts read (run names, per-module equivariance logging)
        self.network_name = f"SteerableViT-{group}-p{patch}-d{depth}"
        self.layers_eq = [[self.embed, *self.blocks]]

    def compile_cores(self, **compile_kwargs) -> None:
        """``torch.compile`` the core of every block (the expansion of the maps stays eager)."""
        for b in self.blocks:
            b.compile_core(**compile_kwargs)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Invariant features ``(B, final_channels)`` before the head."""
        t = self.blocks(self.embed(GeometricTensor(x, self.in_type)))
        h = self.norm.normalise(t.tensor).flatten(2)                                   # (B, C, N)
        W, b = self.to_invariant.expand_parameters() if self.to_invariant.training else \
            (self.to_invariant.matrix, self.to_invariant.expanded_bias)
        f = torch.einsum("oc,bcn->bon", W.to(h.dtype), h)
        if b is not None:
            f = f + b.to(f.dtype)[None, :, None]
        return f.mean(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x``: ``(B, in_channels, image_size, image_size)``; returns ``(B, n_classes)``."""
        return self.head(self.features(x))
