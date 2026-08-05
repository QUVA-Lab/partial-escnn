"""Count how many times each stage of the basis regeneration runs per forward pass.

    cd benchmarks
    python count_calls.py -c o2_profile

Tells us whether the cost is a few big calls or thousands of tiny ones, and which
level of the nesting (block pair / j_basis / j_cg / restriction index) multiplies out.
"""

import argparse
from collections import Counter

import torch

from common import CONFIGS, build_model, mark_dirty, set_deterministic_params

import escnn2.kernels.wignereckart_solver as wes
from escnn2.kernels.irreps_mapping import IrrepsMapFourierBLact


def instrument():
    counts = Counter()
    shapes = Counter()

    def wrap(cls, meth, label, shape_of=None):
        orig = getattr(cls, meth)

        def wrapper(self, *a, **kw):
            counts[label] += 1
            out = orig(self, *a, **kw)
            if shape_of is not None:
                try:
                    shapes[(label, shape_of(out))] += 1
                except Exception:
                    pass
            return out

        wrapper._orig = orig
        setattr(cls, meth, wrapper)

    for cls in (wes.LearnableWignerEckartBasis, wes.LearnableRestrictedWignerEckartBasis):
        wrap(cls, "coeff", f"{cls.__name__}.coeff", lambda t: tuple(t.shape))
        wrap(cls, "sample_harmonics", f"{cls.__name__}.sample_harmonics")
    wrap(IrrepsMapFourierBLact, "forward", "IrrepsMap.forward", lambda t: tuple(t.shape))
    wrap(IrrepsMapFourierBLact, "get_fourier_transforms", "IrrepsMap.get_fourier_transforms")
    return counts, shapes


def restore():
    for cls in (wes.LearnableWignerEckartBasis, wes.LearnableRestrictedWignerEckartBasis):
        for meth in ("coeff", "sample_harmonics"):
            f = getattr(cls, meth)
            if hasattr(f, "_orig"):
                setattr(cls, meth, f._orig)
    for meth in ("forward", "get_fourier_transforms"):
        f = getattr(IrrepsMapFourierBLact, meth)
        if hasattr(f, "_orig"):
            setattr(IrrepsMapFourierBLact, meth, f._orig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--configs", nargs="*", default=["o2_profile"])
    args = ap.parse_args()

    for name in args.configs:
        cfg = CONFIGS[name]
        model, in_type = build_model(cfg, learnable=True)
        set_deterministic_params(model)

        counts, shapes = instrument()
        mark_dirty(model)
        model.expand_parameters()
        restore()

        print(f"\n=== {name} : calls per single expand_parameters() ===")
        for k, v in sorted(counts.items(), key=lambda kv: -kv[1]):
            print(f"  {v:6d}  {k}")

        by_label = {}
        for (label, shp), n in shapes.items():
            by_label.setdefault(label, []).append((n, shp))
        for label, entries in by_label.items():
            entries.sort(key=lambda e: -e[0])
            tot_elems = sum(n * torch.Size(s).numel() for n, s in entries)
            print(f"\n  {label}: {len(entries)} distinct shapes, {sum(n for n,_ in entries)} calls,"
                  f" {tot_elems} total elements touched")
            for n, s in entries[:8]:
                print(f"      {n:5d} x {s}  ({torch.Size(s).numel()} elems)")

        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
