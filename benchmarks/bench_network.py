"""End-to-end benchmark on the project's actual networks.

    cd benchmarks
    python bench_network.py                 # 2D SteerableCNN, learnable vs fixed
    python bench_network.py --net cnn3d     # 3D

Single layers can hide two things that matter in practice: how the per-layer fused
maps add up in GPU memory, and how long the one-off build takes for a whole model.
"""

import argparse
import time

import torch

import common  # noqa: F401  (sets up sys.path for escnn2/networks)
import escnn2.basissampler_singleblock as sbs
import escnn2.kernels.wignereckart_solver as wes
from escnn2.kernels.irreps_mapping import IrrepsMapFourierBLact, set_grad_flag
from networks import SteerableCNN
from networks.networks_cnn import SteerableCNN3D

torch.set_float32_matmul_precision("high")

# The two fusion levels are independent switches, so measure them separately.
MODES = {
    "original":    dict(basis=False, coeff=False, ds=False, assembly=False),
    "coeff-fused": dict(basis=False, coeff=True, ds=False, assembly=True),
    "direct-sum":  dict(basis=False, coeff=True, ds=True, assembly=True),
    "both-fused":  dict(basis=True, coeff=True, ds=True, assembly=True),
}

# Each entry is (builder, input shape). `iteration` shifts every layer_id by
# 100*iteration; every build in a process needs its own value, otherwise the
# global IrrepsMapFourierBLact cache hands a previous model's CUDA-resident
# irrepmap to a freshly constructed CPU layer.
NETS = {
    "cnn2d": (
        lambda learn, it: SteerableCNN(
            n_classes=10, n_channels=1, mnist_type="single", N=-1, f=True,
            learn_eq=learn, L_in=2, L_out=2, iteration=it,
        ),
        (8, 1, 29, 29),
    ),
    "cnn2d_c8": (
        lambda learn, it: SteerableCNN(
            n_classes=10, n_channels=1, mnist_type="single", N=8, f=False,
            learn_eq=learn, L_in=2, L_out=2, iteration=it,
        ),
        (8, 1, 29, 29),
    ),
    "cnn3d": (
        lambda learn, it: SteerableCNN3D(
            n_classes=10, n_channels=1, N=-1, f=False,
            learn_eq=learn, L_in=2, L_out=2, iteration=it,
        ),
        (2, 1, 17, 17, 17),
    ),
}

_ITER = [10]  # monotonically increasing, unique per build in this process


def fused_stats(model):
    """(#basis-level maps, #samplers without one, bytes of basis-level maps,
    #direct-sum fusions among the latter, their bytes)."""
    total, n_fused, n_skipped, n_ds, ds_bytes = 0, 0, 0, 0, 0
    for m in model.modules():
        if isinstance(m, sbs.SingleBlockBasisSampler):
            f = getattr(m, "_fused", None)
            if f is False or f is None:
                if m._irrepmaps:
                    n_skipped += 1
                    ds = getattr(m, "_fused_ds", None)
                    if ds not in (None, False):
                        n_ds += 1
                        ds_bytes += ds.nbytes
            else:
                n_fused += 1
                total += f.nbytes
    return n_fused, n_skipped, total, n_ds, ds_bytes


def run(net, learn, iters, warmup, mode="both-fused", batch=None):
    sbs.FUSE_LEARNABLE_BASIS = MODES[mode]["basis"]
    wes.FUSE_COEFF = MODES[mode]["coeff"]
    sbs.FUSE_DIRECT_SUM = MODES[mode]["ds"]
    sbs.OUT_OF_PLACE_ASSEMBLY = MODES[mode]["assembly"]
    builder, shape = NETS[net]
    if batch:
        shape = (batch, *shape[1:])
    torch.manual_seed(0)

    _ITER[0] += 1
    t0 = time.perf_counter()
    model = builder(learn, _ITER[0]).cuda()
    build_s = time.perf_counter() - t0

    x = torch.randn(*shape, device="cuda")
    opt = torch.optim.Adam(model.parameters(), lr=0.0)
    model.train()
    loss_fn = torch.nn.CrossEntropyLoss()
    labels = torch.randint(0, 10, (shape[0],), device="cuda")

    def step():
        opt.zero_grad(set_to_none=True)
        out = model(x)
        if isinstance(out, tuple):
            out = out[0]
        loss_fn(out.tensor if hasattr(out, "tensor") else out, labels).backward()
        opt.step()

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    step()
    first_s = time.perf_counter() - t0

    for _ in range(warmup):
        step()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        step()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / iters * 1e3

    n_fused, n_skipped, fused_bytes, n_ds, ds_bytes = fused_stats(model) if learn else (0, 0, 0, 0, 0)
    peak = torch.cuda.max_memory_allocated() / 1024 ** 2
    n_ims = len({id(m) for m in model.modules() if isinstance(m, IrrepsMapFourierBLact)})

    del model, opt
    torch.cuda.empty_cache()
    return dict(ms=ms, build_s=build_s, first_s=first_s, n_fused=n_fused,
                n_skipped=n_skipped, fused_mib=fused_bytes / 1024 ** 2, peak_mib=peak,
                n_ds=n_ds, ds_mib=ds_bytes / 1024 ** 2,
                n_irrepmaps=n_ims)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", nargs="*", default=["cnn2d", "cnn2d_c8", "cnn3d"])
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--no-fuse", action="store_true", help="measure the original path")
    ap.add_argument("--batch", type=int, default=None, help="override the batch size")
    ap.add_argument("--modes", nargs="*", default=None, choices=list(MODES))
    args = ap.parse_args()

    modes = ["original"] if args.no_fuse else (args.modes or list(MODES))
    for net in args.net:
        print(f"\n=== {net} ===")
        fixed = run(net, learn=False, iters=args.iters, warmup=args.warmup, batch=args.batch)
        print(f"  fixed equivariance      : {fixed['ms']:8.2f} ms/iter"
              f"   build {fixed['build_s']:5.1f} s   peak {fixed['peak_mib']:7.0f} MiB")

        base = None
        for mode in modes:
            r = run(net, learn=True, iters=args.iters, warmup=args.warmup, mode=mode, batch=args.batch)
            base = base or r["ms"]
            print(f"  learnable {mode:12s}  : {r['ms']:8.2f} ms/iter"
                  f"   build {r['build_s']:5.1f} s   peak {r['peak_mib']:7.0f} MiB"
                  f"   x{r['ms']/fixed['ms']:5.1f} vs fixed"
                  f"   x{base/r['ms']:5.1f} vs original")
            if MODES[mode]["basis"] or MODES[mode]["ds"]:
                print(f"      irrepmaps {r['n_irrepmaps']}, basis-level maps {r['n_fused']}"
                      f" (T total {r['fused_mib']:.0f} MiB); over budget: {r['n_skipped']},"
                      f" of which direct-sum fused {r['n_ds']} ({r['ds_mib']:.0f} MiB);"
                      f" first step {r['first_s']:.1f} s")

    sbs.FUSE_LEARNABLE_BASIS = True
    wes.FUSE_COEFF = True
    sbs.FUSE_DIRECT_SUM = True
    sbs.OUT_OF_PLACE_ASSEMBLY = True


if __name__ == "__main__":
    main()
