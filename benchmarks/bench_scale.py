"""Scaling and profiling of the steerable networks on one GPU: how close do they get to saturating an
A100 as the batch (and width) grows, and where does the time go?

    cd benchmarks
    python bench_scale.py sweep  [--only point|grid2d|grid3d]       batch / width sweep until memory is full
    python bench_scale.py profile [--only ...]                       torch.profiler at the largest fitting size

Sweep: for each model, training steps (forward, backward, Adam; bf16 autocast) at growing batch sizes
until an out-of-memory error or the size list ends. Per size: median step time, throughput, peak memory
and, from ``nvidia-smi`` sampled every 100 ms during the timed steps, mean power and SM / memory-bus
utilisation. Profile: 3 steps under torch.profiler at the largest size the sweep reached (or a given
size); reports GPU busy fraction (sum of kernel time over wall time), kernels per step, and the
operators with the most GPU and the most CPU time; writes a Chrome trace.

Models (learnt = recipe: square likelihood + positive-definite, L 2 / L_out 4):
  point:  SteerablePointNet O(3), 1024 points per cloud, conv (fixed and learnt), attention and
          Equiformer (learnt), 4 and 16 channels
  grid2d: SteerableGridNet O(2), 56x56, conv and attention (learnt), 8 channels
  grid3d: SteerableGridNet O(3), 28^3, conv and attention (learnt), 8 channels
"""

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

import common  # noqa: F401  (sets up sys.path)
import escnn2.kernels.irreps_mapping as imm
from networks.networks_grid import SteerableGridNet
from networks.networks_point import SteerablePointNet

DEV = "cuda"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scale_results")
_IT = [0]


def _iteration():
    _IT[0] += 1
    return _IT[0]


def build(kind, arch, learn, channels):
    imm.LIKELIHOOD, imm.POSITIVE_DEFINITE = ("square", True) if learn else ("grid", False)
    try:
        if kind == "point":
            return SteerablePointNet(group="O3", n_classes=10, channels=channels, learn_eq=learn, L_in=2, L_out=4,
                                     iteration=_iteration(), layer=arch, heads=4, blocks=1).to(DEV)
        dim = 2 if kind == "grid2d" else 3
        return SteerableGridNet(dim=dim, group="O2" if dim == 2 else "O3", n_classes=10, channels=channels,
                                layer=arch, heads=4, learn_eq=learn, iteration=_iteration()).to(DEV)
    finally:
        imm.LIKELIHOOD, imm.POSITIVE_DEFINITE = "grid", False


def make_batch(kind, b):
    g = torch.Generator().manual_seed(0)
    if kind == "point":
        n = 1024
        pos = torch.randn(b * n, 3, generator=g)
        pos = pos / pos.norm(dim=1, keepdim=True) * torch.rand(b * n, 1, generator=g)
        normal = torch.nn.functional.normalize(torch.randn(b * n, 3, generator=g), dim=1)
        bt = torch.arange(b).repeat_interleave(n)
        return (pos.to(DEV), normal.to(DEV), bt.to(DEV)), torch.randint(0, 10, (b,), generator=g).to(DEV)
    size = (56, 56) if kind == "grid2d" else (28, 28, 28)
    return (torch.randn((b, 1) + size, generator=g).to(DEV),), torch.randint(0, 10, (b,), generator=g).to(DEV)


def step(model, opt, kind, inp, y, b):
    with torch.autocast(DEV, dtype=torch.bfloat16):
        out = model(*inp, n_clouds=b) if kind == "point" else model(*inp)
        loss = torch.nn.functional.cross_entropy(out.float(), y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()


class Sampler:
    """nvidia-smi sampling of power, SM and memory-bus utilisation during a block of steps."""

    def __enter__(self):
        dev = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
        self.p = subprocess.Popen(["nvidia-smi", "-i", dev, "--query-gpu=power.draw,utilization.gpu,utilization.memory",
                                   "--format=csv,noheader,nounits", "-lms", "100"],
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        return self

    def __exit__(self, *a):
        self.p.terminate()
        out, _ = self.p.communicate(timeout=10)
        rows = [list(map(float, r.split(","))) for r in out.strip().splitlines() if r.count(",") == 2]
        self.stats = np.mean(rows, 0).tolist() if rows else [float("nan")] * 3


def measure(kind, arch, learn, channels, b, steps=8, warmup=3):
    model = build(kind, arch, learn, channels)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    inp, y = make_batch(kind, b)
    torch.cuda.reset_peak_memory_stats()
    for _ in range(warmup):
        step(model, opt, kind, inp, y, b)
    torch.cuda.synchronize()
    times = []
    with Sampler() as s:
        for _ in range(steps):
            t0 = time.perf_counter()
            step(model, opt, kind, inp, y, b)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
    ms = 1e3 * float(np.median(times))
    res = dict(kind=kind, arch=arch, learn=learn, channels=channels, batch=b, ms=ms, per_s=b / ms * 1e3,
               peak_gib=torch.cuda.max_memory_allocated() / 2**30, power_w=s.stats[0], sm_util=s.stats[1],
               mem_util=s.stats[2], params=sum(p.numel() for p in model.parameters()))
    del model, opt, inp, y
    torch.cuda.empty_cache()
    return res


CONFIGS = {
    "point": [(arch, learn, c, [32, 64, 128, 256, 512]) for arch, learn in
              (("conv", False), ("conv", True), ("attention", True), ("equiformer", True)) for c in (4, 16)],
    "grid2d": [(arch, True, 8, [128, 256, 512, 1024, 2048]) for arch in ("conv", "attention")],
    "grid3d": [(arch, True, 8, [8, 16, 32, 64]) for arch in ("conv", "attention")],
}


def sweep(only):
    os.makedirs(OUT, exist_ok=True)
    results = []
    for kind, cfgs in CONFIGS.items():
        if only and kind != only:
            continue
        for arch, learn, c, batches in cfgs:
            for b in batches:
                try:
                    r = measure(kind, arch, learn, c, b)
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    print(f"{kind:6s} {arch:10s} {'learnt' if learn else 'fixed':6s} c{c:<3d} batch {b:5d}: out of memory", flush=True)
                    break
                results.append(r)
                print(f"{kind:6s} {arch:10s} {'learnt' if learn else 'fixed':6s} c{c:<3d} batch {b:5d}: {r['ms']:8.1f} ms "
                      f"{r['per_s']:8.0f}/s {r['peak_gib']:5.1f} GiB {r['power_w']:4.0f} W SM {r['sm_util']:3.0f}% "
                      f"mem-bus {r['mem_util']:3.0f}%", flush=True)
                with open(os.path.join(OUT, f"sweep_{only or 'all'}.json"), "w") as fh:
                    json.dump(results, fh, indent=1)


def profile(only):
    from torch.profiler import ProfilerActivity, profile as tprofile
    os.makedirs(OUT, exist_ok=True)
    largest = {}
    for f in os.listdir(OUT):
        if f.startswith("sweep_") and f.endswith(".json"):
            for r in json.load(open(os.path.join(OUT, f))):
                k = (r["kind"], r["arch"], r["learn"], r["channels"])
                largest[k] = max(largest.get(k, 0), r["batch"])
    targets = [("point", "conv", True, 16), ("point", "attention", True, 16), ("point", "equiformer", True, 16),
               ("grid2d", "attention", True, 8), ("grid3d", "attention", True, 8), ("grid2d", "conv", True, 8)]
    for kind, arch, learn, c in targets:
        if only and kind != only:
            continue
        b = largest.get((kind, arch, learn, c))
        if not b:
            continue
        model = build(kind, arch, learn, c)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        inp, y = make_batch(kind, b)
        for _ in range(3):
            step(model, opt, kind, inp, y, b)
        torch.cuda.synchronize()
        n_steps = 3
        with tprofile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            t0 = time.perf_counter()
            for _ in range(n_steps):
                step(model, opt, kind, inp, y, b)
            torch.cuda.synchronize()
            wall = time.perf_counter() - t0
        events = prof.key_averages()
        kernel_us = sum(e.self_device_time_total for e in events if e.device_type.name == "CUDA")
        n_kernels = sum(e.count for e in events if e.device_type.name == "CUDA")
        tag = f"{kind}_{arch}_c{c}_b{b}"
        prof.export_chrome_trace(os.path.join(OUT, f"trace_{tag}.json"))
        print(f"\n=== {tag}: wall {wall / n_steps * 1e3:.1f} ms/step, GPU kernel time {kernel_us / 1e3 / n_steps:.1f} ms/step "
              f"(busy {100 * kernel_us / 1e6 / wall:.0f}%), {n_kernels / n_steps:.0f} kernels/step")
        print("top operators by GPU time:")
        print(events.table(sort_by="self_cuda_time_total", row_limit=14, max_name_column_width=60))
        print("top operators by CPU time:")
        print(events.table(sort_by="self_cpu_time_total", row_limit=12, max_name_column_width=60))
        del model, opt, inp, y
        torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["sweep", "profile"])
    ap.add_argument("--only", choices=["point", "grid2d", "grid3d"], default=None)
    a = ap.parse_args()
    (sweep if a.mode == "sweep" else profile)(a.only)
