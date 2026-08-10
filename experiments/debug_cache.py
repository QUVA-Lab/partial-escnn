"""Minimal reproduction: cache behavior across forward->backward->forward."""
import sys, torch, copy
sys.path.append("..")
from escnn import nn, group
from escnn2.r2convolution import R2Conv
from escnn2 import gspaces
from escnn2.kernels.irreps_mapping import IrrepsMapFourierBLact, set_grad_flag
from escnn2.kernels.wignereckart_solver import LearnableWignerEckartBasis

torch.set_float32_matmul_precision("high")
def build():
    act = gspaces.flipRot2dOnR2(N=-1)
    in_type = nn.FieldType(act, [group.directsum([act.irreps[i] for i in range(4)])] * 32)
    out_type = nn.FieldType(act, [group.directsum([act.irreps[i] for i in range(4)])] * 48)
    return R2Conv(in_type, out_type, kernel_size=3, learnable_eq=True, stride=1, padding=1, bias=False, L=4).cuda()

torch.manual_seed(42)
m = build(); m.train()
d = nn.FieldType(m.in_type.gspace, m.in_type.representations)(torch.randn(4, m.in_type.size, 3, 3, device="cuda"))
imap = [x for n,x in m.named_modules() if isinstance(x,IrrepsMapFourierBLact)][0]
lwebs = [x for n,x in m.named_modules() if isinstance(x,LearnableWignerEckartBasis)]

print(f"State after init: ftsv={imap._fts_version}, recompute={set_grad_flag.recompute_ft[imap]}")

# Forward 1
m.zero_grad(); o1 = m(d)
print(f"State after fwd1:  ftsv={imap._fts_version}, recompute={set_grad_flag.recompute_ft[imap]}, cache_v={lwebs[0]._coeff_cache_version}")

# Backward 1
o1.tensor.sum().backward()
print(f"State after bwd1:  ftsv={imap._fts_version}, recompute={set_grad_flag.recompute_ft[imap]}, cache_v={lwebs[0]._coeff_cache_version}")

# Forward 2
m.zero_grad()
print(f"State before fwd2: ftsv={imap._fts_version}, recompute={set_grad_flag.recompute_ft[imap]}, cache_v={lwebs[0]._coeff_cache_version}")

# Monkey-patch to trace exactly what happens
_orig_coeff = lwebs[0].coeff
def traced_coeff(basis_idx, cg_idx):
    print(f"  coeff({basis_idx},{cg_idx}): ftsv={imap._fts_version}, cache_v={lwebs[0]._coeff_cache_version}, recompute={set_grad_flag.recompute_ft.get(imap,False)}")
    return _orig_coeff(basis_idx, cg_idx)
lwebs[0].coeff = traced_coeff.__get__(lwebs[0])

_orig_get_ft = imap.get_fourier_transforms
def traced_get_ft(psis):
    print(f"  get_fourier_transforms called, recompute={set_grad_flag.recompute_ft[imap]}")
    r = _orig_get_ft(psis)
    print(f"  get_fourier_transforms done, ftsv={imap._fts_version}")
    return r
imap.get_fourier_transforms = traced_get_ft.__get__(imap)

try:
    o2 = m(d).tensor
    print("Forward 2 OK")
    o2.sum().backward()
    print("Backward 2 OK")
except Exception as e:
    print(f"FAIL in fwd2/bwd2: {type(e).__name__}")
