"""Op-level profile of a full training step of a project network.

    cd benchmarks
    python profile_network.py --net cnn2d            # learnable
    python profile_network.py --net cnn2d --fixed    # fixed equivariance, for contrast

Where `profile_hotpath.py` looks at one layer, this shows what a whole
SteerableCNN step spends its time on once the basis reconstruction is fused:
the remaining learnable-specific overhead is spread over many layers and is
easy to misattribute from single-layer numbers.
"""

import argparse
import time
from collections import Counter

import torch
from torch.profiler import ProfilerActivity, profile

from bench_network import NETS

torch.set_float32_matmul_precision("high")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", default="cnn2d", choices=list(NETS))
    ap.add_argument("--fixed", action="store_true")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--topk", type=int, default=25)
    ap.add_argument("--trace", default=None, help="write a chrome trace here")
    args = ap.parse_args()

    builder, shape = NETS[args.net]
    torch.manual_seed(0)
    model = builder(not args.fixed, 7).cuda()
    x = torch.randn(*shape, device="cuda")
    labels = torch.randint(0, 10, (shape[0],), device="cuda")
    opt = torch.optim.Adam(model.parameters(), lr=0.0)
    loss_fn = torch.nn.CrossEntropyLoss()
    model.train()

    def step():
        opt.zero_grad(set_to_none=True)
        out = model(x)
        if isinstance(out, tuple):
            out = out[0]
        loss_fn(out.tensor if hasattr(out, "tensor") else out, labels).backward()
        opt.step()

    for _ in range(5):
        step()
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(args.iters):
        step()
    torch.cuda.synchronize()
    print(f"unprofiled: {(time.perf_counter() - t0) / args.iters * 1e3:.2f} ms/iter")

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(args.iters):
            step()
        torch.cuda.synchronize()

    ev = prof.key_averages()
    n = args.iters
    launches = sum(e.count for e in ev if e.key == "cudaLaunchKernel") / n
    cpu = sum(e.self_cpu_time_total for e in ev) / n / 1e3
    gpu = sum(e.self_device_time_total for e in ev) / n / 1e3
    print(f"cudaLaunchKernel/iter {launches:.0f}   self CPU {cpu:.2f} ms/iter"
          f"   self CUDA {gpu:.2f} ms/iter")
    print(ev.table(sort_by="self_cpu_time_total", row_limit=args.topk))
    print(ev.table(sort_by="self_device_time_total", row_limit=15))
    if args.trace:
        prof.export_chrome_trace(args.trace)


if __name__ == "__main__":
    main()
