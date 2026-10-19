"""Point convolution training-step time and memory: escnn vs escnn2, fixed vs learnable.

    cd benchmarks
    python bench_pointconv.py
    python bench_pointconv.py --edges 100000 --channels 8

One R3PointConv (SO(3)) between ``channels`` copies of the band-limited regular
representation (frequencies <= 1, i.e. the fields a FourierELU acts on), on a random
cloud with a k-nearest-neighbour graph of ``edges`` edges. Forward + backward, timed
after warm-up. Variants:

* escnn: ``escnn.nn.R3PointConv`` (evaluates the full basis at every edge)
* escnn2 fixed / learnable: ``escnn2.pointconv.R3PointConv`` with the factorised path
* escnn2 learnable, per-edge: the same layer through escnn's per-edge computation
  (``FACTORISED_POINTCONV = False``), to show why the factorised path is needed
"""

import argparse
import time
from typing import Any, cast

import torch

import common  # noqa: F401  (sets up sys.path)
import escnn
import escnn2.pointconv.rd_point_convolution as rdp
from escnn.nn import FieldType, GeometricTensor
from escnn2 import gspaces as g2
from escnn2.pointconv import R3PointConv

torch.backends.cuda.matmul.allow_tf32 = True
_LID = [40000]


def make_layer(kind, in_t, out_t):
    def cutoff(r):
        return 2 * r

    if kind == "escnn":
        return escnn.nn.R3PointConv(in_t, out_t, width=1.0, n_rings=3, frequencies_cutoff=cutoff)
    _LID[0] += 10
    return R3PointConv(in_t, out_t, width=1.0, n_rings=3, frequencies_cutoff=cutoff,
                       learnable_eq=kind.startswith("learnable"), layer_id=_LID[0], L=2, L_out=2)


def run(kind, in_t, out_t, n_points, edges, iters=10, warmup=3):
    torch.manual_seed(0)
    layer = make_layer(kind, in_t, out_t).cuda()
    pos = torch.rand(n_points, 3, device="cuda") * (n_points / 1000) ** (1 / 3)
    k = max(1, edges // n_points)
    d = torch.cdist(pos, pos)
    nn_idx = d.topk(k, largest=False).indices                       # (N, k)
    edge_index = torch.stack([nn_idx.reshape(-1), torch.arange(n_points, device="cuda").repeat_interleave(k)])
    scale = d.gather(1, nn_idx).max()
    x = GeometricTensor(torch.randn(n_points, in_t.size, device="cuda"), in_t, pos / scale)
    rdp.FACTORISED_POINTCONV = kind != "learnable per-edge"

    def step():
        layer.zero_grad(set_to_none=True)
        y = layer(x, edge_index)
        y.tensor.square().mean().backward()

    try:
        for _ in range(warmup):
            step()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for _ in range(iters):
            step()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / iters * 1e3
        mem = torch.cuda.max_memory_allocated() / 2 ** 20
        res = (ms, mem, layer.weights.numel(), edge_index.shape[1])
    except torch.cuda.OutOfMemoryError:
        res = None
    finally:
        rdp.FACTORISED_POINTCONV = True
    del layer
    torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edges", type=int, nargs="*", default=[10_000, 100_000, 1_000_000])
    ap.add_argument("--channels", type=int, nargs="*", default=[2, 8])
    ap.add_argument("--points_per_edge", type=float, default=1 / 32, help="nodes = edges * this")
    args = ap.parse_args()

    gs = g2.rot3dOnR3()
    G = gs.fibergroup
    rho = cast(Any, G).bl_regular_representation(1)   # SO(3)-specific method
    kinds = ["escnn", "fixed", "learnable", "learnable per-edge"]
    print(f"{'ch':>3s} {'edges':>8s} | " + " | ".join(f"{k:>22s}" for k in kinds))
    for ch in args.channels:
        in_t = out_t = FieldType(gs, [rho] * ch)
        for E in args.edges:
            n_points = max(64, int(E * args.points_per_edge))
            cells = []
            for kind in kinds:
                r = run(kind, in_t, out_t, n_points, E)
                cells.append("out of memory" if r is None else f"{r[0]:8.2f} ms {r[1]:7.0f} MiB")
            print(f"{ch:3d} {E:8d} | " + " | ".join(f"{c:>22s}" for c in cells), flush=True)


if __name__ == "__main__":
    main()
