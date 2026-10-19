"""Does AMP pay off once the convolutions are large? fp32 vs fp16 vs bf16, 3D.

    cd benchmarks
    python bench_amp_scaling.py                          # default sweep
    python bench_amp_scaling.py --channels 1 8 --batch 32

The model is the one `experiments/medical_mnist2d.py` trains on the 3D MedMNIST
sets (`SteerableCNN3D.from_group("SO3", ...)`, 28^3 input, 11 classes), with
`channels` (the script's `-c`) scaling the number of copies of every field type:
convolution FLOPs grow ~quadratically with it, while the learnable basis work
(per pair of field *types*) stays the same. A full training step as in the script:
autocast forward, task + KL + alignment loss, (scaled) backward, Adam step.
Learnable layers, plus fixed equivariance in fp32 as a reference point.
cuDNN defaults are kept (fp32 convolutions may use TF32, as in the script).
"""

import argparse
import time

import torch
from torch.amp.grad_scaler import GradScaler
from escnn import nn as enn

import common  # noqa: F401  (sets up sys.path)
from escnn2.kernels.irreps_mapping import IrrepsMapFourierBLact
from networks.networks_cnn import SteerableCNN3D
from test_network_equivalence import aux_losses

# test_network_equivalence makes cuDNN deterministic and disables TF32 for its own
# comparisons; restore the PyTorch defaults the experiment scripts run with.
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.allow_tf32 = True

DTYPES = {"fp32": None, "fp16": torch.float16, "bf16": torch.bfloat16}
_IT = [300]


def build(channels, learn):
    _IT[0] += 1
    return SteerableCNN3D.from_group(
        "SO3", mnist_type="single", n_classes=11, n_channels=1, learn_eq=learn,
        channels=channels, iteration=_IT[0], L_in=2, L_out=4,
        activation=enn.GatedNonLinearityUniform,
    ).cuda().train()


def time_mode(model, ims, x, y, mode, iters, warmup):
    dtype = DTYPES[mode]
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    scaler = GradScaler("cuda", enabled=mode == "fp16")

    def step():
        with torch.autocast("cuda", dtype=dtype or torch.float16, enabled=dtype is not None):
            loss = torch.nn.functional.cross_entropy(model(x), y)
            if ims:
                kl, kl_u, sh = aux_losses(ims)
                loss = loss + kl + kl_u + 5 * sh
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)

    for _ in range(warmup):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(iters):
        step()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3, torch.cuda.max_memory_allocated() / 2**20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--channels", type=int, nargs="*", default=[1, 4, 8, 16])
    ap.add_argument("--batch", type=int, nargs="*", default=[32, 128])
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--no-fixed", action="store_true")
    args = ap.parse_args()

    print(f"{'ch':>3s} {'batch':>5s} {'params':>8s} | {'fixed fp32':>10s} | "
          f"{'learn fp32':>10s} {'fp16':>8s} {'bf16':>8s} | {'fp16 x':>6s} {'bf16 x':>6s} | "
          f"{'mem fp32':>8s} {'fp16':>7s} {'bf16':>7s}")
    for ch in args.channels:
        torch.manual_seed(0)
        learn = build(ch, True)
        ims = list({id(m): m for m in learn.modules() if isinstance(m, IrrepsMapFourierBLact)}.values())
        fixed = None if args.no_fixed else build(ch, False)
        n_params = sum(p.numel() for p in learn.parameters())
        # first step builds the fused maps; keep it out of the timings
        x0 = torch.randn(2, 1, 28, 28, 28, device="cuda")
        learn(x0).sum().backward()
        for b in args.batch:
            x = torch.randn(b, 1, 28, 28, 28, device="cuda")
            y = torch.randint(0, 11, (b,), device="cuda")
            row = {}
            try:
                if fixed is not None:
                    row["fixed"] = time_mode(fixed, [], x, y, "fp32", args.iters, args.warmup)
                for mode in DTYPES:
                    row[mode] = time_mode(learn, ims, x, y, mode, args.iters, args.warmup)
            except torch.cuda.OutOfMemoryError:
                print(f"{ch:3d} {b:5d}  out of memory")
                torch.cuda.empty_cache()
                continue
            f32 = row["fp32"][0]
            fx = f"{row['fixed'][0]:8.1f}ms" if "fixed" in row else "       -  "
            print(f"{ch:3d} {b:5d} {n_params/1e6:7.2f}M | {fx} | "
                  f"{f32:8.1f}ms {row['fp16'][0]:6.1f}ms {row['bf16'][0]:6.1f}ms | "
                  f"{f32/row['fp16'][0]:5.2f}x {f32/row['bf16'][0]:5.2f}x | "
                  f"{row['fp32'][1]:7.0f}M {row['fp16'][1]:6.0f}M {row['bf16'][1]:6.0f}M", flush=True)
        del learn, fixed
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
