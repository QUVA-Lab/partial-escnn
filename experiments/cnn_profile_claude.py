"""Profile / time a single learnable-equivariance conv layer, switchable per mode.

A flagged variant of cnn_profile.py: same layer and profiler setup, but the
implementation under test can be selected without editing the file.

    cd experiments
    python cnn_profile_claude.py                  # learnable + full fusion, writes a trace
    python cnn_profile_claude.py -m original      # learnable, fusion off (pre-optimisation)
    python cnn_profile_claude.py -m fixed         # ordinary escnn conv, for reference
    python cnn_profile_claude.py --compare        # time every mode, print a table, no trace
    python cnn_profile_claude.py --no-trace       # time one mode, skip the profiler

Modes:
    fused     basis-level constant map (one GEMM per layer) + coeff-level fusion  [default]
    coeff     coeff-level fusion only
    original  neither; rebuilds the basis from its per-irrep-pair blocks
    fixed     learnable_eq=False, i.e. escnn's cached basis expansion

Defaults match the configuration currently set up in cnn_profile.py (O(2), L=4,
128->128 fields of 4 irreps, batch 32, 28x28). See benchmarks/README.md for what the
fusion does and the measured effect.
"""

import argparse
import sys
import time

import torch

sys.path.append("..")
from networks import CNN, SteerableCNN, SteerableRPP, RPPBlock
from escnn2.r2convolution import R2Conv
from escnn2 import gspaces
from escnn2.implicit_kernels.implicitconv import ImplicitConv

import escnn2.basissampler_singleblock as sbs
import escnn2.kernels.wignereckart_solver as wes
from escnn2.basissampler_singleblock import SingleBlockBasisSampler

from escnn import nn, group

torch.set_float32_matmul_precision("high")

# mode -> (learnable_eq, basis-level fusion, coeff-level fusion)
MODES = {
    "fused": (True, True, True),
    "coeff": (True, False, True),
    "original": (True, False, False),
    "fixed": (False, False, False),
}


def build_model(args, mode):
    """Build the layer for `mode`.

    `layer_id` is deliberately left at None: _RdConv then takes max(existing)+1, so
    every model built in this process gets its own IrrepsMapFourierBLact rather than
    picking up a cached one from an earlier build (which would still live on the
    device that build left it on, and fail with a device mismatch).
    """
    learnable, fuse_basis, fuse_coeff = MODES[mode]
    sbs.FUSE_LEARNABLE_BASIS = fuse_basis
    wes.FUSE_COEFF = fuse_coeff

    act = (
        gspaces.flipRot2dOnR2(N=-1)
        if args.group == "O2"
        else gspaces.rot2dOnR2(N=-1)
    )
    rho = group.directsum([act.irreps[i] for i in range(args.n_irreps)])
    in_type = nn.FieldType(act, [rho] * args.in_fields)
    out_type = nn.FieldType(act, [rho] * args.out_fields)

    kwargs = dict(kernel_size=args.kernel_size, stride=1, padding=1, bias=False)
    if learnable:
        kwargs.update(learnable_eq=True, L=args.L)

    return R2Conv(in_type, out_type, **kwargs).cuda(), in_type


def fusion_summary(model):
    """How many samplers ended up on each fusion level, and what the maps cost.

    Note this is independent of in_fields/out_fields: a sampler is built per pair of
    *representations*, so widening the layer does not enlarge the fused map.
    """
    basis_level, coeff_level, mib = 0, 0, 0.0
    for m in model.modules():
        if isinstance(m, SingleBlockBasisSampler) and m._irrepmaps:
            fused = getattr(m, "_fused", None)
            if fused:
                basis_level += 1
                mib += fused.nbytes / 1024 ** 2
            else:
                coeff_level += 1
    return basis_level, coeff_level, mib


def make_step(model, in_type, args):
    """A training step: forward, backward, optimizer step.

    The loss is a stand-in whose only job is to produce gradients for every
    parameter, including the likelihood's Fourier coefficients.
    """
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    loss_fn = torch.nn.CrossEntropyLoss()
    model.train()

    n_classes = args.out_fields
    data = in_type(
        torch.randn(
            args.batch, in_type.size, args.size, args.size,
            device="cuda", dtype=torch.float32,
        )
    )
    labels = torch.randint(0, n_classes, (args.batch,), device="cuda")

    def step():
        optimizer.zero_grad(set_to_none=True)
        pred = model(data).tensor.view(args.batch, -1, n_classes)
        pred = torch.mean(pred, dim=1)
        loss = loss_fn(pred, labels)
        loss.backward()
        optimizer.step()

    return step


def time_mode(args, mode):
    """Time a full training iteration.

    Timing the whole step is the only honest measurement here: the normalised Fourier
    coefficients stay cached until the fts_in backward hook fires, so a forward-only
    loop measures a cache hit rather than the basis rebuild.
    """
    model, in_type = build_model(args, mode)
    step = make_step(model, in_type, args)

    t0 = time.perf_counter()
    step()  # the first call also builds the fused maps
    torch.cuda.synchronize()
    first = time.perf_counter() - t0

    for _ in range(args.warmup):
        step()
    torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(args.iters):
        step()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - start) / args.iters * 1e3

    info = fusion_summary(model) if MODES[mode][0] else (0, 0, 0.0)
    peak = torch.cuda.max_memory_allocated() / 1024 ** 2
    del model
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    return ms, info, first, peak


def profile_mode(args, mode):
    model, in_type = build_model(args, mode)
    print(model)
    step = make_step(model, in_type, args)

    WAIT, WARMUP, ACTIVE, REPEAT = 10, 10, 3, 1
    prof = torch.profiler.profile(
        schedule=torch.profiler.schedule(
            wait=WAIT, warmup=WARMUP, active=ACTIVE, repeat=REPEAT
        ),
        on_trace_ready=torch.profiler.tensorboard_trace_handler(args.logdir),
        record_shapes=True,
        with_stack=True,
        profile_memory=True,
    )
    prof.start()
    for i in range(100):
        prof.step()
        if i >= (WAIT + WARMUP + ACTIVE) * REPEAT:
            break
        step()
    prof.stop()

    bl, cl, mib = fusion_summary(model) if MODES[mode][0] else (0, 0, 0.0)
    del model
    torch.cuda.empty_cache()

    # Re-measured outside the profiler: its overhead is substantial for this many
    # small ops (~2x on the unfused path), so the trace is for attribution, not for
    # absolute timings.
    ms, _, first, peak = time_mode(args, mode)
    print(f"\nmode={mode}  {ms:.2f} ms/iter unprofiled"
          f"   first step {first:.2f} s   peak {peak:.0f} MiB")
    if MODES[mode][0]:
        print(f"  samplers: {bl} on the basis-level GEMM ({mib:.1f} MiB),"
              f" {cl} on coeff-level fusion")
    print(f"  trace written to {args.logdir}")


def main():
    parser = argparse.ArgumentParser(
        description="Profile / time the learnable degree-of-equivariance conv path.",
    )
    parser.add_argument(
        "-m", "--mode", type=str, default="fused", choices=list(MODES),
        help="which implementation to run (default: fused)",
    )
    parser.add_argument(
        "--compare", action="store_true",
        help="time every mode and print a table instead of writing a trace",
    )
    parser.add_argument(
        "--no-trace", action="store_true", help="time only, skip the profiler",
    )
    parser.add_argument("-g", "--group", type=str, default="O2", choices=["O2", "SO2"])
    parser.add_argument("-L", type=int, default=4, help="bandlimit of the likelihood")
    parser.add_argument("--n_irreps", type=int, default=4, help="irreps per field")
    parser.add_argument("--in_fields", type=int, default=128)
    parser.add_argument("--out_fields", type=int, default=128)
    parser.add_argument("-k", "--kernel_size", type=int, default=3)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--size", type=int, default=28, help="spatial size")
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument(
        "--logdir", type=str, default="/home/larsve/log/claude_learn_extra_large"
    )
    args = parser.parse_args()

    try:
        if args.compare:
            print(f"{args.group}, L={args.L}, {args.in_fields}->{args.out_fields} fields"
                  f" of {args.n_irreps} irreps, k={args.kernel_size}, batch={args.batch},"
                  f" {args.size}x{args.size}\n")
            results = {mode: time_mode(args, mode) for mode in MODES}
            base = results["original"][0]
            for mode, (ms, (bl, cl, mib), first, peak) in results.items():
                rel = "reference" if mode == "original" else f"x{base / ms:5.1f} vs original"
                line = (f"  {mode:9s} {ms:8.2f} ms/iter   {rel:18s}"
                        f" peak {peak:6.0f} MiB   first step {first:5.2f} s")
                if bl:
                    line += f"   [{bl} basis-level GEMM, {mib:.1f} MiB]"
                elif cl and MODES[mode][2]:
                    line += f"   [{cl} sampler on coeff-level fusion]"
                print(line)
        elif args.no_trace:
            ms, (bl, cl, mib), first, peak = time_mode(args, args.mode)
            print(f"mode={args.mode}  {ms:.2f} ms/iter"
                  f"   first step {first:.2f} s   peak {peak:.0f} MiB")
            if MODES[args.mode][0]:
                print(f"  samplers: {bl} on the basis-level GEMM ({mib:.1f} MiB),"
                      f" {cl} on coeff-level fusion")
        else:
            profile_mode(args, args.mode)
    finally:
        # Leave the process defaults as the library ships them.
        sbs.FUSE_LEARNABLE_BASIS = True
        wes.FUSE_COEFF = True


if __name__ == "__main__":
    main()
