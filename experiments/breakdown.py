"""Break down where time goes inside the learnable conv forward/backward."""
import sys
import time

import torch

sys.path.append("..")
from escnn2.r2convolution import R2Conv
from escnn2 import gspaces
from escnn import nn, group
from escnn2.kernels import irreps_mapping as I
from escnn2.kernels import wignereckart_solver as W

torch.set_float32_matmul_precision("high")

act = gspaces.flipRot2dOnR2(N=-1)
in_type = nn.FieldType(act, [group.directsum([act.irreps[i] for i in range(4)])] * 32)
out_type = nn.FieldType(act, [group.directsum([act.irreps[i] for i in range(4)])] * 48)
model = R2Conv(
    in_type, out_type, kernel_size=3, learnable_eq=True, stride=1, padding=1,
    bias=False, L=4,
).cuda()
opt = torch.optim.SGD(model.parameters(), lr=0.01)
B = 32

cnt = {"fwd_total": 0.0, "basisexp": 0.0, "conv": 0.0, "sample_harm": 0.0, "n_sh": 0}

# Time the whole forward, the basis expansion, and the actual conv.
orig_expand = model.expand_parameters
orig_sh = W.LearnableWignerEckartBasis.sample_harmonics


def expand():
    torch.cuda.synchronize(); t = time.perf_counter()
    r = orig_expand()
    torch.cuda.synchronize(); cnt["basisexp"] += time.perf_counter() - t
    return r


def sh(self, points, out=None):
    torch.cuda.synchronize(); t = time.perf_counter()
    r = orig_sh(self, points, out)
    torch.cuda.synchronize(); cnt["sample_harm"] += time.perf_counter() - t
    cnt["n_sh"] += 1
    return r


model.expand_parameters = expand
W.LearnableWignerEckartBasis.sample_harmonics = sh

for i in range(15):
    data = in_type(torch.randn(B, in_type.size, 28, 28, device="cuda"))
    opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    pred = model(data).tensor.view(B, -1, 48).mean(1)
    torch.cuda.synchronize(); cnt["fwd_total"] += time.perf_counter() - t0
    loss = torch.nn.functional.cross_entropy(pred, torch.randint(0, 48, (B,), device="cuda"))
    loss.backward()
    opt.step()

torch.cuda.synchronize()
n = 15
print(f"fwd_total   : {cnt['fwd_total']/n*1e3:8.3f} ms/iter")
print(f"expand_params: {cnt['basisexp']/n*1e3:8.3f} ms/iter")
print(f"sample_harm : {cnt['sample_harm']/n*1e3:8.3f} ms/iter  ({cnt['n_sh']/n:.1f} calls/iter)")
