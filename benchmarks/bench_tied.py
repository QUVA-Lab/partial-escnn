"""Cost of tied symmetry breaking (escnn2.tied_breaking): training steps with TIED_BREAKING off and on.

    cd benchmarks
    python bench_tied.py [--steps 20]

Learnt networks with the recommended recipe (square, positive-definite, L 2 / L_out 4), bf16 training steps
(forward, backward, Adam), median over ``--steps`` after 3 warm-up steps, peak memory; tying needs 2 + P
expansions of each layer's kernel per step instead of 1 (P = TIED_PROBES), or 2 with ``TIED_BATCHED`` (the
equivariant part and the probes in one vmapped expansion; settings marked "b"), or one expansion at rescaled
coefficients with the norms from constant Gram matrices (``TIED_METHOD = "gram"``; settings marked "g"):

* point conv: SteerablePointNet O(3), 4 channels, 32 clouds x 1024 points (R3PointConv)
* point attention: the same with attention layers
* grid conv 2D: SteerableGridNet O(2), 8 channels, 56^2, batch 128 (R2Conv)
* grid conv 3D: SteerableGridNet O(3), 8 channels, 28^3, batch 8 (R3Conv)
* ViT: SteerableViT O(2), 16 fields, depth 6, 128^2, batch 64 (escnn2.Linear and R2Conv)
* CNN3D (MedMNIST3D): SteerableCNN3D O(3) as medical_mnist2d.py builds it for MedMNIST3D, 28^3, batch 32
"""

import argparse
import time

import torch

import common  # noqa: F401  (sets up sys.path)
import escnn2.kernels.irreps_mapping as imm
import escnn2.tied_breaking as tb
from networks.networks_grid import SteerableGridNet
from networks.networks_point import SteerablePointNet
from networks.networks_vit import SteerableViT

DEV = "cuda"
_IT = [700]


def it():
    _IT[0] += 1
    return _IT[0]


def point(layer):
    def make():
        return SteerablePointNet(group="O3", n_classes=10, channels=4, learn_eq=True, L_in=2, L_out=4, iteration=it(),
                                 layer=layer, heads=4)

    def data():
        g = torch.Generator().manual_seed(0)
        b, n = 32, 1024
        pos = torch.randn(b * n, 3, generator=g)
        pos = pos / pos.norm(dim=1, keepdim=True) * torch.rand(b * n, 1, generator=g)
        normal = torch.nn.functional.normalize(torch.randn(b * n, 3, generator=g), dim=1)
        bt = torch.arange(b).repeat_interleave(n)
        y = torch.randint(0, 10, (b,), generator=g)
        return (pos.to(DEV), normal.to(DEV), bt.to(DEV)), dict(n_clouds=b), y.to(DEV)
    return make, data


def grid(dim):
    def make():
        return SteerableGridNet(dim=dim, group="O2" if dim == 2 else "O3", n_classes=10, channels=8, layer="conv",
                                learn_eq=True, iteration=it())

    def data():
        g = torch.Generator().manual_seed(0)
        b, size = (128, (56, 56)) if dim == 2 else (8, (28, 28, 28))
        return (torch.randn((b, 1) + size, generator=g).to(DEV),), {}, torch.randint(0, 10, (b,), generator=g).to(DEV)
    return make, data


def vit():
    def make():
        return SteerableViT(group="O2", n_classes=10, image_size=128, patch=8, fields=16, depth=6, learn_eq=True,
                            iteration=it())

    def data():
        g = torch.Generator().manual_seed(0)
        return (torch.randn(64, 3, 128, 128, generator=g).to(DEV),), {}, torch.randint(0, 10, (64,), generator=g).to(DEV)
    return make, data


def cnn3d():
    def make():
        from escnn import nn as enn
        from networks.networks_cnn import SteerableCNN3D
        return SteerableCNN3D.from_group("O3", mnist_type="single", n_classes=11, n_channels=1, learn_eq=True,
                                         normalise_basis=True, one_eq=False, channels=1, iteration=it(), L_in=2,
                                         L_out=4, activation=enn.GatedNonLinearityUniform, invariant=True)

    def data():
        g = torch.Generator().manual_seed(0)
        return (torch.randn(32, 1, 28, 28, 28, generator=g).to(DEV),), {}, torch.randint(0, 11, (32,), generator=g).to(DEV)
    return make, data


MODELS = {"point conv": point("conv"), "point attention": point("attention"), "grid conv 2D": grid(2),
          "grid conv 3D": grid(3), "ViT": vit(), "CNN3D (MedMNIST3D)": cnn3d()}


def measure(make, data, steps):
    imm.LIKELIHOOD, imm.POSITIVE_DEFINITE = "square", True
    model = make().to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    args, kw, y = data()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for i in range(steps + 3):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast(DEV, dtype=torch.bfloat16):
            loss = torch.nn.functional.cross_entropy(model(*args, **kw).float(), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        if i == 0:
            first = time.perf_counter() - t0
        if i >= 3:
            times.append(time.perf_counter() - t0)
    times.sort()
    out = 1e3 * times[len(times) // 2], torch.cuda.max_memory_allocated() / 2**30, first
    del model, opt
    torch.cuda.empty_cache()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--alphas", default="none,0.1,0.5")
    ap.add_argument("--methods", default="probes,batched,gram",
                    help="tied settings per alpha: probes (one by one), batched (TIED_BATCHED, 'b'), gram ('g')")
    ap.add_argument("--models", default=None, help="comma-separated substrings of the model names")
    a = ap.parse_args()
    modes = {"probes": ("", "probes", False), "batched": ("b", "probes", True), "gram": ("g", "gram", True)}
    settings = [("none", None)] + [(f"{al}{modes[m][0]}", (float(al),) + modes[m][1:]) for al in a.alphas.split(",")
                                   if al != "none" for m in a.methods.split(",")]
    for name, (make, data) in MODELS.items():
        if a.models and not any(x.lower() in name.lower() for x in a.models.split(",")):
            continue
        base = None
        for alpha, cfg in settings:
            tb.TIED_BREAKING = None if cfg is None else cfg[0]
            tb.TIED_METHOD = "gram" if cfg is None else cfg[1]
            tb.TIED_BATCHED = True if cfg is None else cfg[2]
            try:
                ms, mem, first = measure(make, data, a.steps)
            except torch.OutOfMemoryError:
                print(f"{name:18s} tied={alpha:5s}: out of memory", flush=True)
                torch.cuda.empty_cache()
                continue
            base = ms if alpha == "none" else base
            rel = f" (x{ms / base:.2f})" if base and alpha != "none" else ""
            print(f"{name:18s} tied={alpha:5s}: {ms:7.1f} ms/step{rel}, peak {mem:5.2f} GiB, first step {first:5.1f} s", flush=True)
    tb.TIED_BREAKING = None
