"""Synthetic point clouds with a known, scale-dependent symmetry.

Ground truth for the learnt degree of equivariance: by construction, which symmetry
the label has at which spatial scale is known, so the per-layer likelihoods of a
learnable-equivariance network can be checked against it.

``orient`` -- *equivariant locally, not globally.* A cloud is a chain of small
    isotropic Gaussian blobs along a rod pointing along x, y or z (3 classes). The rod
    is randomly rotated about its own axis, tilted by a few degrees, shifted and its
    blob spacing jittered, so only the direction of its axis carries the label. A
    neighbourhood the size of a blob looks the same in every orientation (no
    information to gain from breaking equivariance); the label only appears at the
    scale of several blobs. Rotations change the label; so do reflections that swap
    the axes.

``orient_nuisance`` -- ``orient`` plus label-independent, rotation-isotropic variation:
    random rod length, blob spacing and size, uneven point density, a global scale and
    1-4 clutter blobs at isotropically random positions. In ``orient`` the invariant
    features hardly vary between clouds, so batch norm can amplify an arbitrarily small
    orientation leak; here the leak has to compete with the nuisance variation.

``tilt`` -- *equivariant to rotations about one axis.* As ``orient_nuisance``, but the label
    is the rod's elevation above the xy-plane (0, 45 or 90 degrees: 3 classes) and its azimuth
    is uniformly random. The label is invariant to every rotation about the z axis (and to
    mirror planes containing z, and to the inversion), and changes under rotations about any
    horizontal axis. The ideal learnt likelihood keeps the rotations about z and breaks the
    rest.

``chiral`` -- *rotation symmetric at every scale, reflection asymmetric.* A cloud is a
    set of short helices, all left-handed or all right-handed (2 classes), each in a
    random orientation and position, the whole cloud randomly rotated. Every rotation
    preserves the label at every scale; every reflection flips it, and handedness is
    visible within a single helix (a local feature).

Samples are generated on the fly, deterministically from ``(seed, index)``.
"""

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch_geometric.data import Data

__all__ = ["SyntheticPoints"]


def _random_rotation(rng) -> np.ndarray:
    return Rotation.random(random_state=rng.integers(2**31)).as_matrix()


def _orient_sample(rng, n_points):
    label = int(rng.integers(3))
    axis = np.eye(3)[label]
    n_blobs = int(rng.integers(6, 10))
    spacing = rng.uniform(0.17, 0.23)
    t = (np.arange(n_blobs) - (n_blobs - 1) / 2) * spacing + rng.normal(0, 0.02, n_blobs)
    centres = t[:, None] * axis[None, :]
    centres += rng.normal(0, 0.03, centres.shape)               # perpendicular wobble
    counts = rng.multinomial(n_points, np.ones(n_blobs) / n_blobs)
    pts = np.concatenate([c + rng.normal(0, 0.035, (k, 3)) for c, k in zip(centres, counts)])
    # rotate about the rod's own axis (label-preserving), tilt a little, shift
    spin = Rotation.from_rotvec(axis * rng.uniform(0, 2 * np.pi)).as_matrix()
    tilt = Rotation.from_rotvec(rng.normal(0, np.deg2rad(5), 3)).as_matrix()
    pts = pts @ spin.T @ tilt.T + rng.normal(0, 0.05, 3)
    return pts, label


def _orient_nuisance_sample(rng, n_points, axis=None, label=None):
    if axis is None:
        label = int(rng.integers(3))
        axis = np.eye(3)[label]
    n_blobs = int(rng.integers(4, 13))
    n_clutter = int(rng.integers(1, 5))
    spacing = rng.uniform(0.12, 0.28)
    sigma = rng.uniform(0.02, 0.06)
    t = (np.arange(n_blobs) - (n_blobs - 1) / 2) * spacing + rng.normal(0, 0.02, n_blobs)
    centres = t[:, None] * axis[None, :] + rng.normal(0, 0.03, (n_blobs, 3))
    sizes = sigma * rng.uniform(0.7, 1.3, n_blobs + n_clutter)
    # clutter: isotropic directions, so it carries no orientation information
    d = rng.normal(0, 1, (n_clutter, 3))
    d *= (rng.uniform(0.3, 0.9, n_clutter) / np.linalg.norm(d, axis=1))[:, None]
    counts = rng.multinomial(n_points, rng.dirichlet(np.full(n_blobs + n_clutter, 2.0)))
    spin = Rotation.from_rotvec(axis * rng.uniform(0, 2 * np.pi)).as_matrix()
    tilt = Rotation.from_rotvec(rng.normal(0, np.deg2rad(5), 3)).as_matrix()
    rod = centres @ spin.T @ tilt.T
    allc = np.concatenate([rod, d])
    pts = np.concatenate([c + rng.normal(0, sz, (k, 3)) for c, sz, k in zip(allc, sizes, counts)])
    return pts * rng.uniform(0.7, 1.3) + rng.normal(0, 0.05, 3), label


def _tilt_sample(rng, n_points):
    label = int(rng.integers(3))
    elevation = np.deg2rad([0.0, 45.0, 90.0][label])
    azimuth = rng.uniform(0, 2 * np.pi)
    axis = np.array([np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])
    return _orient_nuisance_sample(rng, n_points, axis=axis, label=label)


def _helix(rng, n, handed):
    turns = 1.5
    s = rng.uniform(0, 1, n)
    phi = 2 * np.pi * turns * s
    # about the size of a first-level neighbourhood of the point networks (radius 0.2):
    # much smaller and the filters there are frequency 0 at the helix's radius, blind
    # to handedness
    radius, pitch = 0.12, 0.15
    pts = np.stack([radius * np.cos(phi), handed * radius * np.sin(phi), pitch * turns * (s - 0.5)], 1)
    return pts + rng.normal(0, 0.008, pts.shape)


def _chiral_sample(rng, n_points):
    label = int(rng.integers(2))
    handed = 1 if label == 1 else -1                              # 1 = right-handed
    n_helices = int(rng.integers(3, 6))
    counts = rng.multinomial(n_points, np.ones(n_helices) / n_helices)
    parts = []
    for k in counts:
        h = _helix(rng, k, handed) @ _random_rotation(rng).T
        # positions inside the unit ball, at least ~0.25 apart is not enforced:
        # overlaps are rare and harmless
        c = rng.normal(0, 1, 3)
        c *= rng.uniform(0.2, 0.8) / np.linalg.norm(c)
        parts.append(h + c)
    pts = np.concatenate(parts) @ _random_rotation(rng).T
    return pts, label


class SyntheticPoints(torch.utils.data.Dataset):
    """``SyntheticPoints(variant, n_samples, n_points, seed)``; items are PyTorch
    Geometric ``Data(pos, x, y)`` with ``x`` a constant feature."""

    num_classes_of = {"orient": 3, "orient_nuisance": 3, "tilt": 3, "chiral": 2}

    def __init__(self, variant: str, n_samples: int, n_points: int = 1024, seed: int = 0):
        assert variant in self.num_classes_of, variant
        self.variant, self.n_samples, self.n_points, self.seed = variant, n_samples, n_points, seed
        self.num_classes = self.num_classes_of[variant]

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        rng = np.random.default_rng([self.seed, idx])
        sample = {"orient": _orient_sample, "orient_nuisance": _orient_nuisance_sample,
                  "tilt": _tilt_sample, "chiral": _chiral_sample}[self.variant]
        pts, label = sample(rng, self.n_points)
        pos = torch.as_tensor(pts, dtype=torch.float32)
        return Data(pos=pos, x=torch.ones(len(pos), 1), y=torch.tensor([label]))
