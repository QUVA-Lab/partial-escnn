import torch, time, sys
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from escnn2.r2convolution import R2Conv
from escnn2 import gspaces
from escnn import nn, group
torch.set_float32_matmul_precision("high")
torch.manual_seed(0)

def build(learnable):
    act = gspaces.flipRot2dOnR2(N=-1)
    in_t = nn.FieldType(act, [group.directsum([act.irreps[i] for i in range(4)])] * 32)
    out_t = nn.FieldType(act, [group.directsum([act.irreps[i] for i in range(4)])] * 48)
    m = R2Conv(in_t, out_t, kernel_size=3, learnable_eq=learnable, stride=1,
               padding=1, bias=False, L=4).cuda()
    return m

def bench(model, B=32, iters=30, warmup=5):
    in_type = model.in_type
    data = in_type(torch.randn(B, in_type.size, 28, 28, device="cuda"))
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    # warmup
    for _ in range(warmup):
        pred = model(data).tensor.view(B, -1, 48).mean(dim=1)
        (pred.sum()).backward()
        opt.step(); opt.zero_grad()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        pred = model(data).tensor.view(B, -1, 48).mean(dim=1)
        (pred.sum()).backward()
        opt.step(); opt.zero_grad()
    torch.cuda.synchronize()
    return (time.perf_counter()-t0)/iters

if __name__ == "__main__":
    for learnable in [False, True]:
        m = build(learnable)
        t = bench(m)
        print(f"learnable={learnable}: {t*1000:.2f} ms/iter")
