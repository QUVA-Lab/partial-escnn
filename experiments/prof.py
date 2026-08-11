"""Profiler for the learnable R2Conv path. Prints top ops by CUDA time
and by CPU time, plus kernel-launch counts."""
import sys

import torch

sys.path.append("..")
from escnn2.r2convolution import R2Conv
from escnn2 import gspaces
from escnn import nn, group

torch.set_float32_matmul_precision("high")

LEARNABLE = True
ITERS = 20


def build(learnable):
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


model, in_type = build(LEARNABLE)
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


for _ in range(5):
    step()

from torch.profiler import ProfilerActivity, profile

with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    for _ in range(ITERS):
        step()
    torch.cuda.synchronize()

print("=" * 80)
print("TOP BY CUDA TIME")
print("=" * 80)
print(
    prof.key_averages().table(
        sort_by="self_cuda_time_total", row_limit=25, max_name_column_width=60
    )
)
print("=" * 80)
print("TOP BY CPU TIME")
print("=" * 80)
print(
    prof.key_averages().table(
        sort_by="self_cpu_time_total", row_limit=25, max_name_column_width=60
    )
)
