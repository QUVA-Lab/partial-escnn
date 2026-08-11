"""Wall-clock benchmark for learnable vs fixed-equivariance R2Conv.

Usage:
    /home/larsve/projects/thesis_venv/bin/python bench.py [--learnable] [--iters N] [--compile]
"""
import argparse
import sys
import time

import torch

sys.path.append("..")
from escnn2.r2convolution import R2Conv
from escnn2 import gspaces
from escnn import nn, group

torch.set_float32_matmul_precision("high")


def build(learnable: bool):
    act = gspaces.flipRot2dOnR2(N=-1)
    in_type = nn.FieldType(
        act, [group.directsum([act.irreps[i] for i in range(4)])] * 32
    )
    out_type = nn.FieldType(
        act, [group.directsum([act.irreps[i] for i in range(4)])] * 48
    )
    model = R2Conv(
        in_type,
        out_type,
        kernel_size=3,
        learnable_eq=learnable,
        stride=1,
        padding=1,
        bias=False,
        L=4,
    ).cuda()
    return model, in_type


def run(learnable: bool, iters: int, warmup: int, do_compile: bool):
    model, in_type = build(learnable)
    if do_compile:
        # The learnable-equivariance basis expansion contains host-side control
        # flow (dict-of-tensors harmonics, dynamic basis dims, a grad-hook flag)
        # that Dynamo cannot trace; ``suppress_errors`` lets it compile the
        # (many) fusible regions and fall back to eager for the rest. Verified
        # numerically equivalent by test_numerics.py.
        import torch._dynamo as _dynamo

        _dynamo.config.suppress_errors = True
        model = torch.compile(model)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    loss_fn = torch.nn.CrossEntropyLoss()
    model.train()

    B = 32

    def step():
        data = in_type(torch.randn(B, in_type.size, 28, 28, device="cuda"))
        labels = torch.randint(0, 48, (B,), device="cuda")
        optimizer.zero_grad(set_to_none=True)
        pred = model(data).tensor.view(B, -1, 48).mean(dim=1)
        loss = loss_fn(pred, labels)
        loss.backward()
        optimizer.step()

    for _ in range(warmup):
        step()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        step()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return dt / iters


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--compile", action="store_true")
    args = p.parse_args()

    for learnable in (False, True):
        ms = run(learnable, args.iters, args.warmup, args.compile) * 1e3
        print(
            f"learnable={learnable!s:5} compile={args.compile!s:5}  {ms:8.2f} ms/iter"
        )
