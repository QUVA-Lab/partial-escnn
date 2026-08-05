"""Shared helpers for the learnable-equivariance benchmarks and numerics tests.

Run everything from this directory (``cd benchmarks``); like the rest of the repo
we rely on ``sys.path`` containing the project root.
"""

import os
import sys

sys.path.append("..")

import torch

from escnn import group, nn

from escnn2 import gspaces
from escnn2.r2convolution import R2Conv
from escnn2.r3convolution import R3Conv
from escnn2.kernels.irreps_mapping import IrrepsMapFourierBLact, set_grad_flag


# ---------------------------------------------------------------------------
# Configurations
# ---------------------------------------------------------------------------
# `layer_id` is deliberately explicit and unique per config: IrrepsMapFourierBLact
# caches instances globally on (layer_id, group, L), and _RdConv._layer_ids is a
# class attribute, so two configs built in one process would otherwise silently
# share their learnt degree of equivariance.

CONFIGS = {
    # The configuration from experiments/cnn_profile.py: the realistic "big" case.
    "o2_profile": dict(
        d=2, flip=True, N=-1, n_irreps=4, in_fields=32, out_fields=48,
        kernel_size=3, L=4, L_out=None, size=28, batch=32, layer_id=1000,
    ),
    "so2_profile": dict(
        d=2, flip=False, N=-1, n_irreps=4, in_fields=32, out_fields=48,
        kernel_size=3, L=4, L_out=None, size=28, batch=32, layer_id=1001,
    ),
    # Smaller 2D cases, cheap enough for the numerics tests.
    "o2_small": dict(
        d=2, flip=True, N=-1, n_irreps=3, in_fields=4, out_fields=6,
        kernel_size=3, L=2, L_out=4, size=9, batch=2, layer_id=1002,
    ),
    "so2_small": dict(
        d=2, flip=False, N=-1, n_irreps=3, in_fields=4, out_fields=6,
        kernel_size=3, L=2, L_out=4, size=9, batch=2, layer_id=1003,
    ),
    # Discrete subgroup: exercises the finite-group branch (bandlimit clipping).
    "d8_small": dict(
        d=2, flip=True, N=8, n_irreps=3, in_fields=4, out_fields=6,
        kernel_size=3, L=2, L_out=2, size=9, batch=2, layer_id=1004,
    ),
    # 3D: the restricted Wigner-Eckart path with much larger tensor products.
    "so3_small": dict(
        d=3, flip=False, N=-1, n_irreps=3, in_fields=2, out_fields=3,
        kernel_size=3, L=2, L_out=2, size=7, batch=1, layer_id=1005,
    ),
    "so3_profile": dict(
        d=3, flip=False, N=-1, n_irreps=3, in_fields=8, out_fields=8,
        kernel_size=3, L=2, L_out=2, size=13, batch=4, layer_id=1006,
    ),
}


def build_model(cfg, learnable, device="cuda", layer_id_offset=0):
    """Build a single conv layer for `cfg`. Returns (model, in_type).

    `layer_id_offset` must be non-zero when rebuilding a config that has already
    been built in this process: IrrepsMapFourierBLact._cached_instances is keyed on
    (layer_id, group, L) and the cached instance keeps the device it was last moved
    to, so reusing an id after a .cuda() gives you a CUDA irrepmap wired into a
    freshly-constructed CPU layer.
    """
    if cfg["d"] == 2:
        gspace = (
            gspaces.flipRot2dOnR2(N=cfg["N"], maximum_frequency=4 * max(cfg["L"], 1))
            if cfg["flip"]
            else gspaces.rot2dOnR2(N=cfg["N"], maximum_frequency=4 * max(cfg["L"], 1))
        )
        conv_cls = R2Conv
    else:
        gspace = (
            gspaces.flipRot3dOnR3(maximum_frequency=4 * max(cfg["L"], 1))
            if cfg["flip"]
            else gspaces.rot3dOnR3(maximum_frequency=4 * max(cfg["L"], 1))
        )
        conv_cls = R3Conv

    rho = group.directsum([gspace.irreps[i] for i in range(cfg["n_irreps"])])
    in_type = nn.FieldType(gspace, [rho] * cfg["in_fields"])
    out_type = nn.FieldType(gspace, [rho] * cfg["out_fields"])

    kwargs = dict(
        kernel_size=cfg["kernel_size"],
        stride=1,
        padding=cfg["kernel_size"] // 2,
        bias=False,
    )
    if learnable:
        # layer_id is offset so the learnable and non-learnable builds of the same
        # config never collide in the global _layer_ids set.
        kwargs.update(
            learnable_eq=True,
            layer_id=cfg["layer_id"] + layer_id_offset,
            L=cfg["L"],
            L_out=cfg["L_out"],
        )

    model = conv_cls(in_type, out_type, **kwargs).to(device)
    return model, in_type


def get_irrepmaps(model):
    return [m for m in model.modules() if isinstance(m, IrrepsMapFourierBLact)]


def set_deterministic_params(model, seed=0, fts_scale=0.5, weight_scale=0.1):
    """Give the model reproducible parameters with a *non-uniform* likelihood.

    ``fts_in`` is initialised to a uniform distribution over the group (exact
    equivariance), which does not exercise the interesting parts of the c^{jj'}
    machinery, so we perturb it. The perturbation is deterministic and generated
    on the CPU so it is identical regardless of device or CUDA version.
    """
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in sorted(model.named_parameters()):
            noise = torch.randn(p.shape, generator=gen, dtype=torch.float32)
            noise = noise.to(p.device, p.dtype)
            if name.endswith("fts_in"):
                p.add_(fts_scale * noise)
            else:
                p.copy_(weight_scale * noise)

    # Mutating fts_in.data behind autograd's back does not fire the backward hook
    # that marks the Fourier normalisation dirty, so do it by hand.
    for irrepmap in get_irrepmaps(model):
        set_grad_flag.recompute_ft[irrepmap] = True

    return model


def make_input(cfg, in_type, device="cuda", seed=1234):
    gen = torch.Generator().manual_seed(seed)
    shape = (cfg["batch"], in_type.size) + (cfg["size"],) * cfg["d"]
    x = torch.randn(shape, generator=gen, dtype=torch.float32)
    return in_type(x.to(device))


def mark_dirty(irrepmaps):
    """Force the irrepmaps to recompute their normalised Fourier coefficients.

    A real training step triggers this through the ``fts_in`` backward hook. Code
    paths that only run forward passes (timing loops, repeated evaluation) must
    call this if they want each iteration to redo the full work.

    Takes a pre-collected list, not the model: walking ``model.modules()`` costs
    ~7 ms for a layer with many irrep-pair blocks, which would swamp the very
    measurement it appears in. (The experiment scripts get this right -- they call
    get_irrepsmaps() once outside the training loop.)
    """
    for irrepmap in irrepmaps:
        set_grad_flag.recompute_ft[irrepmap] = True
