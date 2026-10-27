"""Steerable point-cloud networks with an optionally learnable degree of equivariance.

Built from :class:`escnn2.pointconv.R3PointConv`, PointNet++-style:

* **encoder** -- per level, centres by farthest-point sampling, edges from the points
  within the level's radius to each centre, a bipartite convolution into the centres
  (``out_coords``), batch norm and a gated non-linearity. With ``layer="attention"`` the
  convolution of every level is a steerable local attention layer
  (:class:`escnn2.pointconv.R3PointAttention`, ``heads`` heads) with the same interface. A level with ratio 1 keeps
  every point (no down-sampling; e.g. molecules).
* :class:`SteerablePointNet` -- encoder, a last convolution to invariant (trivial)
  fields, per-cloud pooling and an MLP: classification or regression.
* :class:`SteerablePointSegNet` -- encoder plus a decoder that interpolates the coarse
  features back onto the finer points (bipartite convolutions over k-nearest-neighbour
  edges), concatenates the encoder's features of that level (skip connections), and ends
  in per-point invariant fields and a per-point MLP: segmentation.

Edge offsets are divided by the level's radius, so every filter lives on rings in
[0, 1] (escnn's grid-unit defaults would leave small-radius filters frequency <= 1).
Layer ids are consecutive (``id_generator``), as the KL regulariser expects.
"""

from typing import List, Optional, Sequence, Tuple

import torch
from escnn import nn
from escnn.group import directsum
from escnn.nn import FieldType, GeometricTensor

from escnn2 import gspaces
from escnn2.pointconv import EquiformerBlock, R3PointAttention, R3PointConv
from escnn2.pointconv.graph_utils import downsample, knn_edges, radius_edges

__all__ = ["SteerablePointNet", "SteerablePointSegNet"]

GROUPS = {
    "SO3": gspaces.rot3dOnR3,
    "O3": gspaces.flipRot3dOnR3,
    "trivial": gspaces.trivialOnR3,
    # rotations about the z axis only: the reference for tasks whose label is invariant to rotations about one axis
    "SO2z": lambda: gspaces.rot2dOnR3(n=-1),
}


class _PointEncoder(torch.nn.Module):
    """Shared construction: gspace, input type, conv / activation factories, encoder."""

    def __init__(self, group, channels, levels, max_freq, act_L, n_rings, max_num_neighbors,
                 learn_eq, one_eq, L_in, L_out, normalise_basis, iteration, in_scalars, use_normals,
                 activation, layer="conv", heads=1, blocks=1, attention="mlp"):
        super().__init__()
        assert activation in ("gated", "fourier"), activation
        assert layer in ("conv", "attention", "equiformer"), layer
        self.layer_kind, self.heads, self.attention_kind = layer, heads, attention
        self.act_kind = activation
        self.group_name = group
        self.gspace = GROUPS[group]()
        self.levels = [tuple(lv) for lv in levels]
        self.max_num_neighbors = max_num_neighbors
        self.act_L = act_L
        self._layer = 0
        one = bool(one_eq)
        self._id = lambda layer: layer * (not one) + 100 * iteration  # noqa: E731
        rings = torch.linspace(0, 1, n_rings).tolist()
        sigma = 0.6 / (n_rings - 1)
        self._conv_kw = dict(rings=rings, sigma=sigma, learnable_eq=learn_eq,
                             normalise_basis=normalise_basis, L=L_in, L_out=L_out)
        self._max_freq = max_freq

        G = self.gspace.fibergroup
        reprs = [self.gspace.trivial_repr] * (1 + in_scalars)
        if use_normals:
            # the normal transforms with the group's action on R^3 (for O(3) its standard representation)
            reprs += ([self.gspace.trivial_repr] * 3 if group == "trivial" else [self.gspace.basespace_action])
        self.in_type = FieldType(self.gspace, reprs)
        self.use_normals = use_normals

        self.convs = torch.nn.ModuleList()
        self.norms = torch.nn.ModuleList()
        self.acts = torch.nn.ModuleList()
        self.blocks = torch.nn.ModuleList()
        t = self.in_type
        self.level_types = [t]
        for k in range(len(self.levels)):
            act = self.activation(channels * 2 ** k)
            self.convs.append(self.level_layer(t, act.in_type))
            self.norms.append(nn.IIDBatchNorm1d(act.in_type))
            self.acts.append(act)
            t = act.out_type
            self.blocks.append(torch.nn.ModuleList(
                [self.transformer_block(t) for _ in range(blocks if layer == "equiformer" else 0)]))
            self.level_types.append(t)

    def conv(self, in_type: FieldType, out_type: FieldType) -> R3PointConv:
        """A convolution with the next layer id."""
        f = self._max_freq
        layer = R3PointConv(in_type, out_type, frequencies_cutoff=lambda r: f * r,
                            layer_id=self._id(self._layer), **self._conv_kw)
        self._layer += 1
        return layer

    def level_layer(self, in_type: FieldType, out_type: FieldType) -> nn.EquivariantModule:
        """An encoder level's layer with the next layer id: a convolution, or (``layer="attention"``)
        a steerable local attention layer whose query, key and value kernels share that id."""
        if self.layer_kind == "conv":
            return self.conv(in_type, out_type)
        f = self._max_freq
        heads = self.heads if len(out_type) % self.heads == 0 else 1
        layer = R3PointAttention(in_type, out_type, heads=heads, frequencies_cutoff=lambda r: f * r,
                                 layer_id=self._id(self._layer), **self._conv_kw)
        self._layer += 1
        return layer

    def transformer_block(self, t: FieldType) -> EquiformerBlock:
        """An Equiformer-style block on a level's centres (``layer="equiformer"``), next layer id."""
        f = self._max_freq
        block = EquiformerBlock(t, heads=self.heads, attention=self.attention_kind, act_L=self.act_L,
                                frequencies_cutoff=lambda r: f * r, layer_id=self._id(self._layer), **self._conv_kw)
        self._layer += 1
        return block

    def activation(self, c: int) -> nn.EquivariantModule:
        """``c`` fields of the irreps up to ``act_L``. "gated": each irrep times a sigmoid of
        its own invariant gate (exactly equivariant); "fourier": a FourierELU on a 40-point
        grid, only approximately equivariant -- enough leakage for a fixed-equivariance
        network to learn orientation-dependent labels."""
        if self.group_name == "trivial":
            return nn.ELU(FieldType(self.gspace, [self.gspace.trivial_repr] * (c * 10)))
        G = self.gspace.fibergroup
        irreps = G.bl_irreps(self.act_L)
        if self.act_kind == "fourier":
            return nn.FourierELU(self.gspace, c, irreps=irreps, type="thomson", N=40)
        field = directsum([G.trivial_representation] * len(irreps) + [G.irrep(*i) for i in irreps])
        return nn.GatedNonLinearityUniform(FieldType(self.gspace, [field] * c))

    def input_tensor(self, pos, batch, normal=None, scalars=None) -> GeometricTensor:
        feats = [torch.ones_like(pos[:, :1])]
        if scalars is not None:
            feats.append(scalars.to(pos.dtype))
        if self.use_normals:
            assert normal is not None, "this network takes surface normals"
            feats.append(normal)
        return GeometricTensor(torch.cat(feats, 1), self.in_type, pos)

    def encode(self, x: GeometricTensor, pos, batch) -> List[Tuple[GeometricTensor, torch.Tensor, torch.Tensor]]:
        """Features, positions and cloud indices at the input and after every level."""
        out = [(x, pos, batch)]
        for (ratio, r), conv, norm, act, blocks in zip(self.levels, self.convs, self.norms, self.acts, self.blocks):
            if ratio < 1:
                _, pos_c, batch_c, edge_index = downsample(pos, batch, ratio, r, self.max_num_neighbors)
                delta = (pos[edge_index[0]] - pos_c[edge_index[1]]) / r
                x = conv(x, edge_index, edge_delta=delta, out_coords=pos_c)
            else:
                pos_c, batch_c = pos, batch
                edge_index = radius_edges(pos, batch, pos, batch, r, self.max_num_neighbors)
                delta = (pos[edge_index[0]] - pos[edge_index[1]]) / r
                x = conv(x, edge_index, edge_delta=delta)
            x = act(norm(x))
            if len(blocks):
                ei = radius_edges(pos_c, batch_c, pos_c, batch_c, r, self.max_num_neighbors)
                d = (pos_c[ei[0]] - pos_c[ei[1]]) / r
                for block in blocks:
                    x = block(x, ei, edge_delta=d)
            pos, batch = pos_c, batch_c
            out.append((x, pos, batch))
        return out


def _pool(x: torch.Tensor, batch: torch.Tensor, n: int, mode: str) -> torch.Tensor:
    pooled = torch.zeros(n, x.shape[1], dtype=x.dtype, device=x.device).index_add_(0, batch, x)
    if mode == "mean":
        pooled = pooled / torch.bincount(batch, minlength=n).clamp(min=1).to(x.dtype)[:, None]
    return pooled


class SteerablePointNet(torch.nn.Module):
    def __init__(
        self,
        group: str = "SO3",
        n_classes: int = 10,
        channels: int = 4,
        levels: Sequence[Tuple[float, float]] = ((0.25, 0.2), (0.25, 0.4), (0.25, 0.8)),
        max_freq: int = 2,
        act_L: int = 1,
        n_rings: int = 3,
        final_channels: int = 64,
        max_num_neighbors: int = 32,
        learn_eq: bool = False,
        one_eq: bool = False,
        L_in: int = 2,
        L_out: int = 2,
        normalise_basis: bool = True,
        iteration: int = 0,
        dropout: float = 0.3,
        in_scalars: int = 0,
        use_normals: bool = True,
        pool: str = "mean",
        final_radius: Optional[float] = None,
        activation: str = "gated",
        head_bn: bool = True,
        head_norm: Optional[str] = None,
        layer: str = "conv",
        heads: int = 4,
        blocks: int = 1,
        attention: str = "mlp",
    ):
        """
        Args:
            group: symmetry group of the convolutions ("SO3", "O3" or "trivial")
            n_classes: number of outputs (classes, or regression targets)
            channels: number of fields after the first level (doubled per level)
            levels: ``(fps ratio, radius)`` per level; ratio 1 keeps every point
            max_freq: maximum frequency of the filters, reached at the outer ring
            act_L: bandlimit of the non-linearities' fields
            n_rings: number of rings of the filters (equally spaced over the radius)
            final_channels: invariant channels of the last convolution
            max_num_neighbors: neighbours per centre in the radius graphs
            learn_eq, one_eq, L_in, L_out, normalise_basis, iteration: as for the CNNs in
                    networks/networks_cnn.py (``iteration`` offsets the layer ids by 100)
            in_scalars: number of invariant per-point input features (besides a constant)
            use_normals: whether surface normals are an input (a vector field)
            pool: per-cloud pooling of the invariant fields, "mean" or "sum"
            final_radius: radius of the last convolution (default 1.5 x the last level's)
            activation: "gated" (exactly equivariant) or "fourier" (FourierELU, approximately)
            head_bn: batch norm after the head's first linear layer (superseded by ``head_norm``)
            head_norm: normalisation of the head, which controls how far it can amplify small
                    differences between features (such as a leak of non-equivariance): "bn"
                    (batch norm after the first linear layer; default), "bn_noaffine" (without
                    its learnt scale and shift), "none", or "spectral" (no batch norm; both
                    linear layers spectrally normalised, so the head is 1-Lipschitz)
            layer: "conv", "attention" (steerable local attention in every encoder level) or
                    "equiformer" (attention levels, each followed by ``blocks`` Equiformer-style
                    blocks on its centres; escnn2.pointconv.EquiformerBlock)
            blocks, attention: Equiformer blocks per level and their attention ("mlp" or "dot")
            heads: attention heads (``layer="attention"``; 1 where a level's fields do not divide)
        """
        super().__init__()
        self.encoder = _PointEncoder(group, channels, levels, max_freq, act_L, n_rings, max_num_neighbors,
                                     learn_eq, one_eq, L_in, L_out, normalise_basis, iteration,
                                     in_scalars, use_normals, activation, layer, heads, blocks, attention)
        self.gspace, self.in_type = self.encoder.gspace, self.encoder.in_type
        self.pool = pool
        self.out_type = FieldType(self.gspace, [self.gspace.trivial_repr] * final_channels)
        self.final_radius = final_radius or self.encoder.levels[-1][1] * 1.5
        self.final_conv = self.encoder.conv(self.encoder.level_types[-1], self.out_type)
        head_norm = head_norm or ("bn" if head_bn else "none")
        assert head_norm in ("bn", "bn_noaffine", "none", "spectral"), head_norm
        lin = (torch.nn.utils.parametrizations.spectral_norm if head_norm == "spectral"
               else (lambda m: m))  # noqa: E731
        norm = {"bn": lambda: torch.nn.BatchNorm1d(128),
                "bn_noaffine": lambda: torch.nn.BatchNorm1d(128, affine=False)}.get(head_norm, torch.nn.Identity)
        self.head = torch.nn.Sequential(
            lin(torch.nn.Linear(final_channels, 128)),
            norm(),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            lin(torch.nn.Linear(128, n_classes)),
        )

    def forward(self, pos: torch.Tensor, normal: Optional[torch.Tensor], batch: torch.Tensor,
                n_clouds: Optional[int] = None, scalars: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            pos: ``(N, 3)`` points of all clouds in the batch
            normal: ``(N, 3)`` surface normals (``None`` if ``use_normals=False``)
            batch: ``(N,)`` cloud index of every point
            n_clouds: number of clouds (``batch.max() + 1``; pass it to avoid a sync)
            scalars: ``(N, in_scalars)`` invariant per-point features

        Returns:
            ``(n_clouds, n_classes)``
        """
        x = self.encoder.input_tensor(pos, batch, normal, scalars)
        x, pos, batch = self.encoder.encode(x, pos, batch)[-1]
        r = self.final_radius
        edge_index = radius_edges(pos, batch, pos, batch, r, self.encoder.max_num_neighbors)
        delta = (pos[edge_index[0]] - pos[edge_index[1]]) / r
        x = self.final_conv(x, edge_index, edge_delta=delta)
        if n_clouds is None:
            n_clouds = int(batch.max().item()) + 1
        return self.head(_pool(x.tensor, batch, n_clouds, self.pool))


class SteerablePointSegNet(torch.nn.Module):
    def __init__(
        self,
        group: str = "SO3",
        n_parts: int = 50,
        n_categories: int = 0,
        channels: int = 4,
        levels: Sequence[Tuple[float, float]] = ((0.25, 0.1), (0.25, 0.2), (0.25, 0.4)),
        max_freq: int = 2,
        act_L: int = 1,
        n_rings: int = 3,
        final_channels: int = 64,
        max_num_neighbors: int = 32,
        knn: int = 3,
        learn_eq: bool = False,
        one_eq: bool = False,
        L_in: int = 2,
        L_out: int = 2,
        normalise_basis: bool = True,
        iteration: int = 0,
        dropout: float = 0.3,
        use_normals: bool = True,
        activation: str = "gated",
        layer: str = "conv",
        heads: int = 4,
        blocks: int = 1,
        attention: str = "mlp",
    ):
        """
        Per-point classification (part segmentation). Arguments as for
        :class:`SteerablePointNet`, plus ``n_parts`` (outputs per point),
        ``n_categories`` (if > 0, a one-hot object category is appended to every point's
        invariant features before the head, as is standard for ShapeNetPart) and ``knn``
        (coarse neighbours each finer point interpolates from in the decoder).
        """
        super().__init__()
        enc = self.encoder = _PointEncoder(group, channels, levels, max_freq, act_L, n_rings,
                                           max_num_neighbors, learn_eq, one_eq, L_in, L_out,
                                           normalise_basis, iteration, 0, use_normals, activation, layer, heads, blocks, attention)
        self.gspace, self.in_type = enc.gspace, enc.in_type
        self.knn = knn
        n = len(enc.levels)
        # decoder, coarsest to finest: interpolate level l+1 onto the points of level l,
        # concatenate level l's encoder features, mix them with a same-level convolution
        self.up_convs = torch.nn.ModuleList()
        self.mix_convs = torch.nn.ModuleList()
        self.dec_norms = torch.nn.ModuleList()
        self.dec_acts = torch.nn.ModuleList()
        t = enc.level_types[n]
        for l in range(n - 1, -1, -1):
            c = channels * 2 ** max(l - 1, 0)
            up_act = enc.activation(c)
            self.up_convs.append(enc.conv(t, up_act.in_type))
            cat = up_act.in_type + enc.level_types[l]
            if l > 0:
                act = enc.activation(c)
                self.mix_convs.append(enc.conv(cat, act.in_type))
                self.dec_norms.append(nn.IIDBatchNorm1d(act.in_type))
                self.dec_acts.append(act)
                t = act.out_type
            else:
                self.out_type = FieldType(self.gspace, [self.gspace.trivial_repr] * final_channels)
                self.mix_convs.append(enc.conv(cat, self.out_type))
        self.n_categories = n_categories
        self.head = torch.nn.Sequential(
            torch.nn.Linear(final_channels + n_categories, 128),
            torch.nn.BatchNorm1d(128),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(128, n_parts),
        )

    def forward(self, pos: torch.Tensor, normal: Optional[torch.Tensor], batch: torch.Tensor,
                category: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Per-point logits ``(N, n_parts)``; ``category`` ``(n_clouds,)`` if ``n_categories``."""
        enc = self.encoder
        x0 = enc.input_tensor(pos, batch, normal)
        feats = enc.encode(x0, pos, batch)
        n = len(enc.levels)
        x, p_c, b_c = feats[n]
        for i, l in enumerate(range(n - 1, -1, -1)):
            skip, p_f, b_f = feats[l]
            r_up = enc.levels[l][1]                     # radius of the coarser level l+1's edges
            edge_index = knn_edges(p_c, b_c, p_f, b_f, self.knn)
            delta = (p_c[edge_index[0]] - p_f[edge_index[1]]) / r_up
            up = self.up_convs[i](x, edge_index, edge_delta=delta, out_coords=p_f)
            cat = nn.tensor_directsum([up, skip])
            r = enc.levels[max(l - 1, 0)][1]
            ei = radius_edges(p_f, b_f, p_f, b_f, r, enc.max_num_neighbors)
            d = (p_f[ei[0]] - p_f[ei[1]]) / r
            x = self.mix_convs[i](cat, ei, edge_delta=d)
            if l > 0:
                x = self.dec_acts[i](self.dec_norms[i](x))
            p_c, b_c = p_f, b_f
        h = x.tensor
        if self.n_categories:
            assert category is not None
            h = torch.cat([h, torch.nn.functional.one_hot(category[batch], self.n_categories).to(h.dtype)], 1)
        return self.head(h)
