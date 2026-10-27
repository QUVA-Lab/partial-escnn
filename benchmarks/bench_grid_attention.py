"""Grid networks (networks_grid.SteerableGridNet): convolution vs attention, fixed vs learnt
equivariance: parameters, time per training step, peak memory.

    cd benchmarks
    python bench_grid_attention.py            (GPU)

2D: O(2), 56x56 single-channel images (Double MNIST size), batch 128. 3D: O(3), 28^3 volumes
(MedMNIST3D size), batch 32. 8 fields after the first of 3 stages, kernels / windows 3, learnt:
L 2 / L_out 4 with the positive-definite likelihood (square). Full training steps (forward,
backward, Adam, bf16 autocast), median of 10 after 3 warm-up steps; attention with checkpointing.
"""

import time

import torch

import common  # noqa: F401  (sets up sys.path)
import escnn2.kernels.irreps_mapping as imm
from networks.networks_grid import SteerableGridNet

DEV = "cuda"


def bench(dim, group, size, batch, layer, learn, iteration):
    imm.LIKELIHOOD, imm.POSITIVE_DEFINITE = ("square", True) if learn else ("grid", False)
    try:
        net = SteerableGridNet(dim=dim, group=group, n_classes=10, channels=8, layer=layer, heads=4,
                               learn_eq=learn, iteration=iteration).to(DEV)
    finally:
        imm.LIKELIHOOD, imm.POSITIVE_DEFINITE = "grid", False
    params = sum(p.numel() for p in net.parameters())
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    x = torch.randn((batch, 1) + (size,) * dim, device=DEV)
    y = torch.randint(0, 10, (batch,), device=DEV)
    torch.cuda.reset_peak_memory_stats()
    times = []
    for i in range(13):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = torch.nn.functional.cross_entropy(net(x).float(), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        if i >= 3:
            times.append(time.perf_counter() - t0)
    times.sort()
    mem = torch.cuda.max_memory_allocated() / 2**20
    del net, opt
    torch.cuda.empty_cache()
    return params, 1e3 * times[len(times) // 2], mem


if __name__ == "__main__":
    print(f"{'setting':10s} {'layer':10s} {'equivariance':12s} {'params':>9s} {'ms/step':>8s} {'peak MiB':>9s}")
    it = 0
    for dim, group, size, batch in ((2, "O2", 56, 128), (3, "O3", 28, 32)):
        for layer in ("conv", "attention"):
            for learn in (False, True):
                it += 1
                p, ms, mem = bench(dim, group, size, batch, layer, learn, it)
                print(f"{dim}D {size}^{dim:<4d} {layer:10s} {'learnt' if learn else 'fixed':12s} {p:9d} {ms:8.1f} {mem:9.0f}", flush=True)
