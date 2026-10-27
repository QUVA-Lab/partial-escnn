"""Fixed vs learnt equivariance for the steerable point networks: parameters, time per training
step and peak memory, for convolution and attention encoders.

    cd benchmarks
    python bench_point_attention.py            (GPU)

Builds SteerablePointNet as experiments/modelnet_points.py does (O(3), 4 channels, gated, L 2 /
L_out 4; learnt: the recommended recipe, square + --pd), times full training steps (forward,
backward, Adam step, bf16 autocast) on a fixed batch of 32 random clouds of 1024 points with
normals (after warm-up steps; the radius graphs are rebuilt every step as in training), and
splits the parameters into kernel weights, likelihood parameters and the rest.
"""

import time

import torch

import common  # noqa: F401  (sets up sys.path)
import escnn2.kernels.irreps_mapping as imm
from networks.networks_point import SteerablePointNet

DEV = "cuda"
STEPS, WARMUP = 20, 5


def build(arch, learn, iteration):
    imm.LIKELIHOOD = "square" if learn else "grid"
    imm.POSITIVE_DEFINITE = bool(learn)
    try:
        return SteerablePointNet(group="O3", n_classes=10, channels=4, max_freq=2, learn_eq=learn, L_in=2, L_out=4,
                                 iteration=iteration, layer=arch, heads=4).to(DEV)
    finally:
        imm.LIKELIHOOD, imm.POSITIVE_DEFINITE = "grid", False


def counts(model):
    maps = list(dict.fromkeys(m for m in model.modules() if isinstance(m, imm.IrrepsMapFourierBLact)))
    lik = sum(p.numel() for m in maps for p in m.likelihood_parameters())
    kern = sum(m.weights.numel() for m in model.modules() if hasattr(m, "weights") and hasattr(m, "basissampler"))
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, kern, lik, len(maps)


def time_steps(model):
    torch.manual_seed(0)
    n, B = 1024, 32
    pos = torch.randn(B * n, 3, device=DEV)
    pos = pos / pos.norm(dim=1, keepdim=True) * torch.rand(B * n, 1, device=DEV)
    normal = torch.nn.functional.normalize(torch.randn(B * n, 3, device=DEV), dim=1)
    batch = torch.arange(B, device=DEV).repeat_interleave(n)
    y = torch.randint(0, 10, (B,), device=DEV)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.train()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for i in range(WARMUP + STEPS):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = torch.nn.functional.cross_entropy(model(pos, normal, batch, n_clouds=B).float(), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        if i >= WARMUP:
            times.append(time.perf_counter() - t0)
    times.sort()
    return 1e3 * times[len(times) // 2], torch.cuda.max_memory_allocated() / 2**20


if __name__ == "__main__":
    print(f"{'encoder':10s} {'equivariance':12s} {'params':>9s} {'kernel w.':>9s} {'likelihood':>10s} {'maps':>5s} "
          f"{'ms/step':>8s} {'peak MiB':>9s}")
    rows = {}
    for it, (arch, learn) in enumerate([("conv", False), ("conv", True), ("attention", False), ("attention", True)]):
        model = build(arch, learn, it)
        total, kern, lik, nmaps = counts(model)
        ms, mem = time_steps(model)
        rows[(arch, learn)] = (total, ms, mem)
        print(f"{arch:10s} {'learnt' if learn else 'fixed':12s} {total:9d} {kern:9d} {lik:10d} {nmaps:5d} {ms:8.1f} {mem:9.0f}")
        del model
        torch.cuda.empty_cache()
    for arch in ("conv", "attention"):
        (pf, tf, mf), (pl, tl, ml) = rows[(arch, False)], rows[(arch, True)]
        print(f"{arch}: learnt / fixed = params x{pl / pf:.2f}, time x{tl / tf:.2f}, memory x{ml / mf:.2f}")
    (pc, tc, mc), (pa, ta, ma) = rows[("conv", True)], rows[("attention", True)]
    print(f"learnt: attention / conv = params x{pa / pc:.2f}, time x{ta / tc:.2f}, memory x{ma / mc:.2f}")
