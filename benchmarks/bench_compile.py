"""torch.compile on the steerable point networks (eager vs compiled training steps).

    cd benchmarks
    python bench_compile.py --explain [--arch equiformer] [--clouds 4]     graph breaks (short)
    python bench_compile.py [--arch equiformer] [--clouds 32]              timing (GPU)

Builds SteerablePointNet as experiments/modelnet_points.py does (O(3), 4 channels, learnt with the
recommended recipe: square + positive-definite, L 2 / L_out 4), on a fixed batch of random clouds
with normals, and times full training steps (forward, backward, Adam, bf16 autocast): eager, then
``torch.compile`` (default mode, ``dynamic=True``: edge counts vary). Reports the compile time and
the median step time after warm-up.
"""

import argparse
import time

import torch

import common  # noqa: F401  (sets up sys.path)
import escnn2.kernels.irreps_mapping as imm
from networks.networks_point import SteerablePointNet

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def build(arch, learn, iteration):
    imm.LIKELIHOOD, imm.POSITIVE_DEFINITE = ("square", True) if learn else ("grid", False)
    try:
        return SteerablePointNet(group="O3", n_classes=10, channels=4, learn_eq=learn, L_in=2, L_out=4,
                                 iteration=iteration, layer=arch, heads=4, blocks=1).to(DEV)
    finally:
        imm.LIKELIHOOD, imm.POSITIVE_DEFINITE = "grid", False


def batch(clouds, n=1024):
    g = torch.Generator().manual_seed(0)
    pos = torch.randn(clouds * n, 3, generator=g)
    pos = pos / pos.norm(dim=1, keepdim=True) * torch.rand(clouds * n, 1, generator=g)
    normal = torch.nn.functional.normalize(torch.randn(clouds * n, 3, generator=g), dim=1)
    b = torch.arange(clouds).repeat_interleave(n)
    y = torch.randint(0, 10, (clouds,), generator=g)
    return pos.to(DEV), normal.to(DEV), b.to(DEV), y.to(DEV)


def step_fn(model, opt, data, clouds):
    pos, normal, b, y = data
    with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
        loss = torch.nn.functional.cross_entropy(model(pos, normal, b, n_clouds=clouds).float(), y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()


def timed(model, data, clouds, steps, warmup):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    t0 = time.perf_counter()
    for _ in range(warmup):
        step_fn(model, opt, data, clouds)
    if DEV == "cuda":
        torch.cuda.synchronize()
    first = time.perf_counter() - t0
    times = []
    for _ in range(steps):
        t1 = time.perf_counter()
        step_fn(model, opt, data, clouds)
        if DEV == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t1)
    times.sort()
    return first, 1e3 * times[len(times) // 2]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="equiformer", choices=["conv", "attention", "equiformer"])
    ap.add_argument("--clouds", type=int, default=32)
    ap.add_argument("--explain", action="store_true")
    ap.add_argument("--fixed", action="store_true", help="fixed instead of learnt equivariance")
    ap.add_argument("--steps", type=int, default=10)
    args = ap.parse_args()
    torch._dynamo.config.cache_size_limit = 256
    learn = not args.fixed
    data = batch(args.clouds)
    if args.explain:
        model = build(args.arch, learn, 1)
        model.train()
        pos, normal, b, y = data
        ex = torch._dynamo.explain(model)(pos, normal, b, n_clouds=args.clouds)
        print(f"graphs {ex.graph_count}, graph breaks {ex.graph_break_count}, ops compiled {ex.op_count}")
        reasons = {}
        for br in ex.break_reasons:
            key = str(br.reason).split("\n")[0][:140]
            reasons[key] = reasons.get(key, 0) + 1
        for k, v in sorted(reasons.items(), key=lambda kv: -kv[1])[:12]:
            print(f"  {v:4d} x {k}")
    else:
        model = build(args.arch, learn, 1)
        first, eager = timed(model, data, args.clouds, args.steps, 3)
        print(f"eager:    first 3 steps {first:.1f} s, median step {eager:.1f} ms", flush=True)
        model = build(args.arch, learn, 2)
        cmodel = torch.compile(model, dynamic=True)
        first, comp = timed(cmodel, data, args.clouds, args.steps, 3)
        print(f"compiled: first 3 steps (incl. compilation) {first:.1f} s, median step {comp:.1f} ms "
              f"-> x{eager / comp:.2f}", flush=True)
