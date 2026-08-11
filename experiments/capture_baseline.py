"""Capture baseline numerical outputs of the learnable-equivariance path.

Saves a reference .pt file that test_numerics.py later compares against.
Run this BEFORE making optimization changes.
"""
import sys

import torch

sys.path.append("..")
from escnn2.r2convolution import R2Conv
from escnn2 import gspaces
from escnn import nn, group

torch.set_float32_matmul_precision("high")

OUT = "baseline_numerics.pt"


def build(learnable, seed=0):
    torch.manual_seed(seed)
    act = gspaces.flipRot2dOnR2(N=-1)
    in_type = nn.FieldType(
        act, [group.directsum([act.irreps[i] for i in range(4)])] * 8
    )
    out_type = nn.FieldType(
        act, [group.directsum([act.irreps[i] for i in range(4)])] * 8
    )
    model = R2Conv(
        in_type, out_type, kernel_size=3, learnable_eq=learnable,
        stride=1, padding=1, bias=True, L=4,
    )
    return model, in_type


def fwd_bwd(learnable, steps=3, seed=0, do_compile=False):
    model, in_type = build(learnable, seed)
    if do_compile:
        import torch._dynamo as _dynamo

        _dynamo.config.suppress_errors = True
        model = torch.compile(model)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    torch.manual_seed(123)
    data = in_type(torch.randn(4, in_type.size, 12, 12))
    target = torch.randint(0, 8, (4,))
    outs = {}
    for s in range(steps):
        opt.zero_grad(set_to_none=True)
        pred = model(data).tensor.mean(dim=(2, 3))
        loss = torch.nn.functional.cross_entropy(pred, target)
        loss.backward()
        opt.step()
        outs[f"pred_{s}"] = pred.detach().clone()
        outs[f"loss_{s}"] = loss.detach().clone()
    # final weights + expanded filter
    outs["weights"] = model.weights.detach().clone()
    with torch.no_grad():
        f, b = model.expand_parameters()
        outs["filter"] = f.clone()
        if b is not None:
            outs["bias"] = b.clone()
    return outs


if __name__ == "__main__":
    ref = {"learnable": fwd_bwd(True), "fixed": fwd_bwd(False)}
    torch.save(ref, OUT)
    print("saved", OUT)
    for k in ref["learnable"]:
        print(" learnable", k, tuple(ref["learnable"][k].shape))
