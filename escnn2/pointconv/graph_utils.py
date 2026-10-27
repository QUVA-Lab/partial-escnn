"""Graph construction for point convolutions: farthest-point sampling and radius
graphs between a point set and a subset of centres.

Uses ``torch_cluster`` when available (as PyTorch Geometric does) and falls back to a
plain-torch implementation otherwise (quadratic in the points per cloud: fine for
clouds of a few thousand points).
"""

from typing import Optional, Tuple

import torch

try:
    import torch_cluster
except ImportError:  # pragma: no cover - exercised only without torch_cluster
    torch_cluster = None

__all__ = ["fps", "radius_edges", "knn_edges", "downsample"]


@torch.compiler.disable  # custom torch_cluster kernels: run eagerly under torch.compile


def fps(pos: torch.Tensor, batch: torch.Tensor, ratio: float, random_start: bool = False) -> torch.Tensor:
    """Indices of ``ceil(ratio * n)`` farthest-point-sampled points per cloud.

    With ``random_start=False`` the first point of every cloud is the start, so the
    selection commutes with rotating the cloud (an equivariance-friendly default).
    """
    if torch_cluster is not None:
        return torch_cluster.fps(pos, batch, ratio=ratio, random_start=random_start)
    out = []
    for b in torch.unique(batch):
        idx = torch.nonzero(batch == b).flatten()
        p = pos[idx]
        n = max(1, int(-(-ratio * len(idx) // 1)))
        sel = torch.empty(n, dtype=torch.long, device=pos.device)
        sel[0] = torch.randint(len(idx), (1,)).item() if random_start else 0
        dist = torch.full((len(idx),), float("inf"), device=pos.device)
        for k in range(1, n):
            dist = torch.minimum(dist, (p - p[sel[k - 1]]).square().sum(-1))
            sel[k] = torch.argmax(dist)
        out.append(idx[sel])
    return torch.cat(out)


@torch.compiler.disable  # custom torch_cluster kernels: run eagerly under torch.compile


def radius_edges(pos: torch.Tensor, batch: torch.Tensor, centres: torch.Tensor,
                 batch_centres: torch.Tensor, r: float, max_num_neighbors: int = 32) -> torch.Tensor:
    """Edges ``(source in pos, target in centres)`` from every point within distance
    ``r`` of a centre (same cloud), at most ``max_num_neighbors`` per centre.

    Returns ``edge_index`` of shape ``(2, m)``, PyTorch Geometric's convention, with
    ``edge_index[1]`` indexing ``centres``.
    """
    if torch_cluster is not None:
        row, col = torch_cluster.radius(pos, centres, r, batch, batch_centres,
                                        max_num_neighbors=max_num_neighbors)
        return torch.stack([col, row], dim=0)
    srcs, dsts = [], []
    for b in torch.unique(batch):
        i_src = torch.nonzero(batch == b).flatten()
        i_dst = torch.nonzero(batch_centres == b).flatten()
        d = torch.cdist(centres[i_dst], pos[i_src])
        d = torch.where(d <= r, d, torch.full_like(d, float("inf")))
        k = min(max_num_neighbors, d.shape[1])
        vals, nn = torch.topk(d, k, dim=1, largest=False)
        keep = torch.isfinite(vals)
        srcs.append(i_src[nn[keep]])
        dsts.append(i_dst[:, None].expand_as(nn)[keep])
    return torch.stack([torch.cat(srcs), torch.cat(dsts)], dim=0)


@torch.compiler.disable  # custom torch_cluster kernels: run eagerly under torch.compile


def knn_edges(pos_src: torch.Tensor, batch_src: torch.Tensor, pos_dst: torch.Tensor,
              batch_dst: torch.Tensor, k: int) -> torch.Tensor:
    """Edges ``(source in pos_src, target in pos_dst)`` from the ``k`` nearest source
    points of every target (same cloud): e.g. to interpolate coarse features onto finer
    points. Returns ``edge_index`` ``(2, m)`` with ``edge_index[1]`` indexing ``pos_dst``.
    """
    if torch_cluster is not None:
        row, col = torch_cluster.knn(pos_src, pos_dst, k, batch_src, batch_dst)
        return torch.stack([col, row], dim=0)
    srcs, dsts = [], []
    for b in torch.unique(batch_dst):
        i_src = torch.nonzero(batch_src == b).flatten()
        i_dst = torch.nonzero(batch_dst == b).flatten()
        nn = torch.cdist(pos_dst[i_dst], pos_src[i_src]).topk(min(k, len(i_src)), dim=1, largest=False).indices
        srcs.append(i_src[nn].reshape(-1))
        dsts.append(i_dst[:, None].expand_as(nn).reshape(-1))
    return torch.stack([torch.cat(srcs), torch.cat(dsts)], dim=0)


@torch.compiler.disable  # custom torch_cluster kernels: run eagerly under torch.compile


def downsample(pos: torch.Tensor, batch: torch.Tensor, ratio: float, r: float,
               max_num_neighbors: int = 32) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """FPS centres plus the radius graph from the points to them.

    Returns ``(idx, pos_centres, batch_centres, edge_index)``.
    """
    idx = fps(pos, batch, ratio)
    pos_c, batch_c = pos[idx], batch[idx]
    edge_index = radius_edges(pos, batch, pos_c, batch_c, r, max_num_neighbors)
    return idx, pos_c, batch_c, edge_index
