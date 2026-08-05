"""Timing benchmark for the learnable degree-of-equivariance path.

    cd benchmarks
    python bench.py                        # all configs, learnable vs fixed
    python bench.py -c o2_profile          # one config
    python bench.py -c o2_profile --parts  # per-stage breakdown

Times a full training iteration (forward + backward + optimizer step), which is
the only honest measurement here: the normalised Fourier coefficients are cached
until the ``fts_in`` backward hook fires, so a forward-only loop reports numbers
the training loop never sees.
"""

import argparse
import json
import time

import torch

from common import (
    CONFIGS, build_model, get_irrepmaps, make_input, mark_dirty,
    set_deterministic_params,
)

torch.set_float32_matmul_precision("high")


def _sync():
    torch.cuda.synchronize()


def time_iters(fn, iters, warmup):
    for _ in range(warmup):
        fn()
    _sync()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    _sync()
    return (time.perf_counter() - start) / iters * 1e3  # ms/iter


def bench_config(name, cfg, learnable, iters=30, warmup=10, parts=False):
    model, in_type = build_model(cfg, learnable=learnable)
    set_deterministic_params(model)
    x = make_input(cfg, in_type)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    model.train()
    # Collect once: the module-tree walk is far more expensive than a training step.
    irrepmaps = get_irrepmaps(model)

    def train_step():
        optimizer.zero_grad(set_to_none=True)
        out = model(x).tensor
        out.square().mean().backward()
        optimizer.step()

    result = {
        "config": name,
        "learnable": learnable,
        "n_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "basis_dim": int(model.basisexpansion.dimension()),
        "train_ms": time_iters(train_step, iters, warmup),
    }

    if parts:
        # Stage breakdown. expand_parameters() is the basis regeneration; the
        # remainder of the forward is the actual convolution.
        def expand_only():
            mark_dirty(irrepmaps)
            model.expand_parameters()

        def expand_fwd():
            mark_dirty(irrepmaps)
            _filter, _bias = model.expand_parameters()
            return _filter

        result["expand_fwd_ms"] = time_iters(expand_only, iters, warmup)

        def expand_bwd():
            optimizer.zero_grad(set_to_none=True)
            mark_dirty(irrepmaps)
            _filter, _ = model.expand_parameters()
            _filter.square().mean().backward()

        result["expand_fwd_bwd_ms"] = time_iters(expand_bwd, iters, warmup)

        # Pure conv cost with a detached, precomputed filter.
        mark_dirty(irrepmaps)
        with torch.no_grad():
            _filter, _ = model.expand_parameters()
        _filter = _filter.detach().clone().requires_grad_(True)
        xt = x.tensor.detach().clone().requires_grad_(True)
        conv_fn = torch.nn.functional.conv2d if cfg["d"] == 2 else torch.nn.functional.conv3d

        def conv_only():
            out = conv_fn(xt, _filter, padding=cfg["kernel_size"] // 2)
            out.square().mean().backward()

        result["conv_fwd_bwd_ms"] = time_iters(conv_only, iters, warmup)

    del model
    torch.cuda.empty_cache()
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--configs", nargs="*", default=None)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--parts", action="store_true", help="per-stage breakdown")
    ap.add_argument("--learnable-only", action="store_true")
    ap.add_argument("-o", "--out", type=str, default=None, help="write JSON results")
    args = ap.parse_args()

    names = args.configs or list(CONFIGS)
    modes = [True] if args.learnable_only else [False, True]

    rows = []
    for name in names:
        cfg = CONFIGS[name]
        per_mode = {}
        for learnable in modes:
            r = bench_config(
                name, cfg, learnable, iters=args.iters, warmup=args.warmup,
                parts=args.parts and learnable,
            )
            per_mode[learnable] = r
            rows.append(r)
        if False in per_mode and True in per_mode:
            fixed, learn = per_mode[False]["train_ms"], per_mode[True]["train_ms"]
            print(
                f"{name:14s} fixed {fixed:8.2f} ms   learnable {learn:8.2f} ms"
                f"   overhead x{learn / fixed:6.1f}"
            )
        else:
            r = per_mode[modes[0]]
            print(f"{name:14s} {'learnable' if modes[0] else 'fixed':10s} {r['train_ms']:8.2f} ms")
        if args.parts:
            r = per_mode.get(True)
            if r and "expand_fwd_ms" in r:
                print(
                    f"{'':14s}   basis expand fwd {r['expand_fwd_ms']:7.2f} ms"
                    f" | expand fwd+bwd {r['expand_fwd_bwd_ms']:7.2f} ms"
                    f" | conv fwd+bwd {r['conv_fwd_bwd_ms']:7.2f} ms"
                    f" | basis_dim {r['basis_dim']}"
                )

    if args.out:
        with open(args.out, "w") as f:
            json.dump(rows, f, indent=2)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
