"""Op-level profile of the learnable steerable-basis regeneration.

    cd benchmarks
    python profile_hotpath.py -c o2_profile

Reports the top ops by CPU and CUDA time, the total kernel-launch count, and how
much of the wall clock the GPU is actually busy for -- the numbers needed to tell
"too much work" apart from "too many tiny launches".
"""

import argparse
import time
from collections import Counter

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from common import (
    CONFIGS, build_model, get_irrepmaps, make_input, mark_dirty,
    set_deterministic_params,
)

torch.set_float32_matmul_precision("high")


def run(name, iters=5, topk=18, python_stack=False):
    cfg = CONFIGS[name]
    model, in_type = build_model(cfg, learnable=True)
    set_deterministic_params(model)
    x = make_input(cfg, in_type)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    model.train()

    def step():
        optimizer.zero_grad(set_to_none=True)
        with record_function("expand_parameters"):
            _filter, _ = model.expand_parameters()
        with record_function("conv"):
            out = torch.nn.functional.conv2d(
                x.tensor, _filter, padding=cfg["kernel_size"] // 2
            ) if cfg["d"] == 2 else torch.nn.functional.conv3d(
                x.tensor, _filter, padding=cfg["kernel_size"] // 2
            )
        with record_function("backward"):
            out.square().mean().backward()
        optimizer.step()

    for _ in range(5):
        step()
    torch.cuda.synchronize()

    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
        with_stack=python_stack,
    ) as prof:
        t0 = time.perf_counter()
        for _ in range(iters):
            step()
        torch.cuda.synchronize()
        wall = (time.perf_counter() - t0) / iters * 1e3

    ka = prof.key_averages()

    print(f"\n=== {name} (learnable) : {wall:.2f} ms/iter wall ===")
    print(f"basis dim {int(model.basisexpansion.dimension())}")

    print(f"\n-- top {topk} ops by CPU time --")
    print(ka.table(sort_by="self_cpu_time_total", row_limit=topk, max_name_column_width=45))

    print(f"\n-- top {topk} ops by CUDA time --")
    print(ka.table(sort_by="self_cuda_time_total", row_limit=topk, max_name_column_width=45))

    # Launch statistics. Exclude our own record_function scopes: their self-CUDA
    # time covers everything nested inside them, so counting them here would
    # double-count the very kernels we are trying to tally.
    scopes = {"expand_parameters", "conv", "backward"}
    kernel_names = Counter()
    total_kernel_us = 0.0
    launches = 0
    for evt in ka:
        if evt.key in scopes:
            continue
        if evt.key == "cudaLaunchKernel" or evt.key == "cudaLaunchKernelExC":
            launches += evt.count
        if evt.self_device_time_total > 0:
            kernel_names[evt.key] += evt.count
            total_kernel_us += evt.self_device_time_total

    print(f"\n-- launch summary (per {iters} iters) --")
    print(f"  wall clock (profiled)          : {wall:.2f} ms/iter")
    print(f"  cudaLaunchKernel calls         : {launches / iters:.0f}/iter")
    print(f"  distinct kernel-producing ops  : {len(kernel_names)}")
    print(f"  op invocations producing CUDA   : {sum(kernel_names.values()) / iters:.0f}/iter")
    print(f"  self CUDA time (leaf ops)      : {total_kernel_us / 1e3 / iters:.2f} ms/iter")
    print(f"  self CPU time                  : {ka.self_cpu_time_total / 1e3 / iters:.2f} ms/iter")
    print("\n  most frequent CUDA ops:")
    for k, v in kernel_names.most_common(10):
        print(f"    {v / iters:8.0f}/iter  {k[:90]}")

    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--configs", nargs="*", default=["o2_profile"])
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--topk", type=int, default=18)
    ap.add_argument("--stack", action="store_true")
    args = ap.parse_args()
    for name in args.configs:
        run(name, iters=args.iters, topk=args.topk, python_stack=args.stack)
