"""Micro-breakdown of what remains in the learnable path after fusion.

    cd benchmarks
    python micro.py -c o2_profile
"""

import argparse
import time

import torch

from common import (
    CONFIGS, build_model, get_irrepmaps, make_input, mark_dirty,
    set_deterministic_params,
)
import escnn2.basissampler_singleblock as sbs

torch.set_float32_matmul_precision("high")


def t(fn, n=50, warmup=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - s) / n * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--configs", nargs="*", default=["o2_profile"])
    args = ap.parse_args()

    for name in args.configs:
        cfg = CONFIGS[name]
        model, in_type = build_model(cfg, learnable=True)
        set_deterministic_params(model)
        x = make_input(cfg, in_type)
        model.train()
        irrepmaps = get_irrepmaps(model)
        im = irrepmaps[0]

        model.expand_parameters()  # build fused map
        sampler = [m for m in model.modules() if isinstance(m, sbs.SingleBlockBasisSampler)][0]
        fused = sampler._fused

        print(f"\n=== {name} ===")
        print(f"  fts_in {tuple(im.fts_in.shape)}  fts_out {tuple(im.fts_out.shape)}"
              f"  T {tuple(fused.T.shape)}  ({fused.nbytes/1024**2:.1f} MiB)")

        def norm_only():
            mark_dirty(irrepmaps)
            im.get_fourier_transforms([])

        def gemm_only():
            fused([im.fts_out])

        def sampler_only():
            sampler(model.grid)

        def expand():
            mark_dirty(irrepmaps)
            model.expand_parameters()

        def full_step():
            model.zero_grad(set_to_none=True)
            out = model(x).tensor
            out.square().mean().backward()

        rows = [
            ("softmax normalisation (fts_in -> fts_out)", norm_only),
            ("fused GEMM (T @ fts_out)", gemm_only),
            ("sampler.forward (norm + GEMM)", sampler_only),
            ("expand_parameters (basis + weights contraction)", expand),
            ("full fwd+bwd", full_step),
        ]
        for label, fn in rows:
            print(f"  {label:48s} {t(fn):7.3f} ms")

        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
