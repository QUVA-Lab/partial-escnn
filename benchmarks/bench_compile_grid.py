"""torch.compile on the steerable grid networks (networks_grid.SteerableGridNet): eager vs regional
compilation (only the attention / Equiformer cores, :meth:`SteerableGridNet.compile_cores`) vs the
whole model.

    cd benchmarks
    python bench_compile_grid.py --dim 2 --layer equiformer [--fixed] [--batch 128] [--no_checkpoint]
    python bench_compile_grid.py --dim 2 --layer equiformer --explain        graph breaks

Per mode, from identical weights (dropout off): the first training step's loss (agreement with
eager), the time of the first 3 steps (incl. compilation), the median step time after warm-up and
the peak memory. Training steps: forward, backward, Adam, bf16 autocast. Learnt layers use the
recommended recipe (square likelihood, positive-definite, L 2 / L_out 4). 2D: O(2), 56x56; 3D: O(3), 28^3.
"""

import argparse
import time

import torch

import common  # noqa: F401  (sets up sys.path)
import escnn2.kernels.irreps_mapping as imm
from networks.networks_grid import SteerableGridNet

DEV = "cuda"


def build(args, iteration):
    learn = not args.fixed
    imm.LIKELIHOOD, imm.POSITIVE_DEFINITE = ("square", True) if learn else ("grid", False)
    try:
        return SteerableGridNet(dim=args.dim, group="O2" if args.dim == 2 else "O3", n_classes=10,
                                channels=args.channels, layer=args.layer, heads=4, learn_eq=learn,
                                iteration=iteration, dropout=0.0, checkpoint=not args.no_checkpoint).to(DEV)
    finally:
        imm.LIKELIHOOD, imm.POSITIVE_DEFINITE = "grid", False


def batch(args):
    g = torch.Generator().manual_seed(0)
    size = (56, 56) if args.dim == 2 else (28, 28, 28)
    x = torch.randn((args.batch, 1) + size, generator=g)
    return x.to(DEV), torch.randint(0, 10, (args.batch,), generator=g).to(DEV)


def step(model, opt, x, y):
    with torch.autocast(DEV, dtype=torch.bfloat16):
        loss = torch.nn.functional.cross_entropy(model(x).float(), y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    return loss.detach()


def run(model, x, y, steps):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    first_loss = float(step(model, opt, x, y))
    for _ in range(2):
        step(model, opt, x, y)
    torch.cuda.synchronize()
    first = time.perf_counter() - t0
    times = []
    for _ in range(steps):
        t1 = time.perf_counter()
        step(model, opt, x, y)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t1)
    times.sort()
    return first_loss, first, 1e3 * times[len(times) // 2], torch.cuda.max_memory_allocated() / 2**30


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dim", type=int, default=2, choices=[2, 3])
    ap.add_argument("--layer", default="equiformer", choices=["conv", "attention", "equiformer"])
    ap.add_argument("--fixed", action="store_true", help="fixed instead of learnt equivariance")
    ap.add_argument("--channels", type=int, default=8)
    ap.add_argument("--batch", type=int, default=None, help="default 128 (2D) / 8 (3D)")
    ap.add_argument("--no_checkpoint", action="store_true")
    ap.add_argument("--modes", default="eager,regional,whole")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--explain", action="store_true")
    args = ap.parse_args()
    args.batch = args.batch or (128 if args.dim == 2 else 8)
    torch._dynamo.config.cache_size_limit = 256
    x, y = batch(args)
    ref = build(args, 1)
    state = ref.state_dict()
    tag = (f"{args.dim}D {args.layer} {'fixed' if args.fixed else 'learnt'} c{args.channels} batch {args.batch}"
           f"{' no-checkpoint' if args.no_checkpoint else ''}")
    if args.explain:
        for mode in ("regional", "whole"):
            model = build(args, 2 if mode == "regional" else 3)
            model.load_state_dict(state)
            if mode == "regional":
                # explain one core: the input and filters of the first Equiformer block / attention layer
                from escnn2.grid_attention import GridAttention
                from escnn2.grid_equiformer import GridEquiformerBlock
                m = next(m for m in model.modules() if isinstance(m, (GridEquiformerBlock, GridAttention)))
                c = m.in_type.size
                xin = torch.randn((2, c) + x.shape[2:], device=DEV)
                ex = torch._dynamo.explain(m.core)(xin, *m.expand())
            else:
                ex = torch._dynamo.explain(model)(x[:2])
            print(f"{tag} [{mode}]: graphs {ex.graph_count}, graph breaks {ex.graph_break_count}, ops {ex.op_count}")
            reasons = {}
            for br in ex.break_reasons:
                key = str(br.reason).split("\n")[0][:140]
                reasons[key] = reasons.get(key, 0) + 1
            for k, v in sorted(reasons.items(), key=lambda kv: -kv[1])[:10]:
                print(f"  {v:4d} x {k}")
        raise SystemExit
    eager_ms = None
    for i, mode in enumerate(args.modes.split(",")):
        model = build(args, 10 + i)
        model.load_state_dict(state)
        if mode == "regional":
            model.compile_cores()
        elif mode == "whole":
            model = torch.compile(model)
        try:
            loss, first, ms, mem = run(model, x, y, args.steps)
        except torch.OutOfMemoryError:
            print(f"{tag} [{mode:8s}]: out of memory", flush=True)
            torch.cuda.empty_cache()
            continue
        eager_ms = ms if mode == "eager" else eager_ms
        speed = f" -> x{eager_ms / ms:.2f}" if eager_ms and mode != "eager" else ""
        print(f"{tag} [{mode:8s}]: first loss {loss:.5f}, first 3 steps {first:6.1f} s, median step {ms:7.1f} ms, "
              f"peak {mem:5.1f} GiB{speed}", flush=True)
        del model
        torch.cuda.empty_cache()
