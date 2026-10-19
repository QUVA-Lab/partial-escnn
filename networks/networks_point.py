"""Steerable point-cloud classifier with an optionally learnable degree of equivariance.

PointNet++-style set abstraction built from :class:`escnn2.pointconv.R3PointConv`:
every level picks centres by farthest-point sampling, connects each to the points
within its radius and convolves from the points to the centres (``out_coords``),
followed by batch norm and a Fourier non-linearity. A last convolution maps to
invariant (trivial) fields, which are mean-pooled per cloud and classified by an MLP.
"""

from typing import Optional, Sequence, Tuple

import torch
from escnn import nn
from escnn.nn import FieldType, GeometricTensor

from escnn2 import gspaces
from escnn2.pointconv import R3PointConv
from escnn2.pointconv.graph_utils import downsample, radius_edges

__all__ = ["SteerablePointNet"]

GROUPS = {
    "SO3": gspaces.rot3dOnR3,
    "O3": gspaces.flipRot3dOnR3,
    "trivial": gspaces.trivialOnR3,
}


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
    ):
        """
        Args:
            group: symmetry group of the convolutions ("SO3", "O3" or "trivial")
            n_classes: number of classes
            channels: number of Fourier fields after the first level (doubled per level)
            levels: ``(fps ratio, radius)`` per set-abstraction level; radii are in the
                    units of the (unit-sphere normalised) input clouds
            max_freq: maximum frequency of the filters, reached at the outer ring
            act_L: bandlimit of the Fourier non-linearities' fields
            n_rings: number of rings of the filters (equally spaced over the radius)
            final_channels: invariant channels of the last convolution
            max_num_neighbors: neighbours per centre in the radius graphs
            learn_eq, one_eq, L_in, L_out, normalise_basis, iteration: as for the CNNs in
                    networks/networks_cnn.py (``iteration`` offsets the layer ids by
                    100 per value, so repeated runs in one process do not share
                    likelihoods)
        """
        super().__init__()
        self.gspace = GROUPS[group]()
        G = self.gspace.fibergroup
        self.levels = list(levels)
        self.max_num_neighbors = max_num_neighbors
        id_generator = lambda layer: layer * (not one_eq) + 100 * iteration  # noqa: E731

        # Filters live on rings in [0, 1]; edge offsets are divided by the level's radius.
        rings = torch.linspace(0, 1, n_rings).tolist()
        sigma = 0.6 / (n_rings - 1)

        def conv(in_type: FieldType, out_type: FieldType, layer: int) -> R3PointConv:
            return R3PointConv(
                in_type, out_type,
                rings=rings,
                sigma=sigma,
                frequencies_cutoff=lambda r: max_freq * r,
                learnable_eq=learn_eq,
                normalise_basis=normalise_basis,
                layer_id=id_generator(layer),
                L=L_in,
                L_out=L_out,
            )

        # input: a constant 1 and the surface normal
        if group == "trivial":
            in_reprs = [self.gspace.trivial_repr] * 4
        else:
            in_reprs = [self.gspace.trivial_repr, G.standard_representation()]
        self.in_type = FieldType(self.gspace, in_reprs)

        self.convs = torch.nn.ModuleList()
        self.norms = torch.nn.ModuleList()
        self.acts = torch.nn.ModuleList()
        t = self.in_type
        for k, _ in enumerate(self.levels):
            c = channels * 2 ** k
            if group == "trivial":
                act = nn.ELU(FieldType(self.gspace, [self.gspace.trivial_repr] * (c * 10)))
            else:
                act = nn.FourierELU(self.gspace, c, irreps=G.bl_irreps(act_L), type="thomson", N=40)
            self.convs.append(conv(t, act.in_type, k))
            self.norms.append(nn.IIDBatchNorm1d(act.in_type))
            self.acts.append(act)
            t = act.out_type

        self.out_type = FieldType(self.gspace, [self.gspace.trivial_repr] * final_channels)
        self.final_radius = self.levels[-1][1] * 1.5
        self.final_conv = conv(t, self.out_type, len(self.levels))
        self.head = torch.nn.Sequential(
            torch.nn.Linear(final_channels, 128),
            torch.nn.BatchNorm1d(128),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(128, n_classes),
        )

    def forward(self, pos: torch.Tensor, normal: torch.Tensor, batch: torch.Tensor,
                n_clouds: Optional[int] = None) -> torch.Tensor:
        """
        Args:
            pos: ``(N, 3)`` points of all clouds in the batch
            normal: ``(N, 3)`` surface normals
            batch: ``(N,)`` cloud index of every point
            n_clouds: number of clouds (``batch.max() + 1``; pass it to avoid a sync)

        Returns:
            logits, ``(n_clouds, n_classes)``
        """
        feats = torch.cat([torch.ones_like(pos[:, :1]), normal], dim=1)
        x = GeometricTensor(feats, self.in_type, pos)

        for (ratio, r), conv, norm, act in zip(self.levels, self.convs, self.norms, self.acts):
            _, pos_c, batch_c, edge_index = downsample(pos, batch, ratio, r, self.max_num_neighbors)
            delta = (pos[edge_index[0]] - pos_c[edge_index[1]]) / r
            x = conv(x, edge_index, edge_delta=delta, out_coords=pos_c)
            x = act(norm(x))
            pos, batch = pos_c, batch_c

        r = self.final_radius
        edge_index = radius_edges(pos, batch, pos, batch, r, self.max_num_neighbors)
        delta = (pos[edge_index[0]] - pos[edge_index[1]]) / r
        x = self.final_conv(x, edge_index, edge_delta=delta)

        # invariant fields -> mean over each cloud
        if n_clouds is None:
            n_clouds = int(batch.max().item()) + 1
        pooled = torch.zeros(n_clouds, x.tensor.shape[1], dtype=x.tensor.dtype, device=x.tensor.device)
        pooled.index_add_(0, batch, x.tensor)
        counts = torch.bincount(batch, minlength=n_clouds).clamp(min=1).to(pooled.dtype)
        return self.head(pooled / counts[:, None])
