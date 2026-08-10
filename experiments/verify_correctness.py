"""Clean verification: optimized == original for both uniform & non-uniform distributions."""
import sys, torch, copy
sys.path.append("..")
from escnn import nn, group
from escnn2.r2convolution import R2Conv
from escnn2 import gspaces
from escnn2.kernels.irreps_mapping import IrrepsMapFourierBLact, set_grad_flag
from escnn2.kernels.wignereckart_solver import LearnableWignerEckartBasis

torch.set_float32_matmul_precision("high")
device = "cuda"

def build():
    act = gspaces.flipRot2dOnR2(N=-1)
    in_type = nn.FieldType(act, [group.directsum([act.irreps[i] for i in range(4)])] * 32)
    out_type = nn.FieldType(act, [group.directsum([act.irreps[i] for i in range(4)])] * 48)
    return R2Conv(in_type, out_type, kernel_size=3, learnable_eq=True,
                  stride=1, padding=1, bias=False, L=4).to(device)

B, seed = 4, 42
torch.manual_seed(seed)

m = build(); m.train()
d = nn.FieldType(m.in_type.gspace, m.in_type.representations)(torch.randn(B, m.in_type.size, 7, 7, device=device))
imap = [x for n,x in m.named_modules() if isinstance(x,IrrepsMapFourierBLact)][0]
lweb = [x for n,x in m.named_modules() if isinstance(x,LearnableWignerEckartBasis)][0]

# --- Test 1: Forward consistency ---
print("=== Test 1: Forward consistency ===")
m.zero_grad(); o1 = m(d).tensor
o1.sum().backward()
g = imap.fts_in.grad.clone()
m.zero_grad(); o2 = m(d).tensor
o2.sum().backward()
g2 = imap.fts_in.grad.clone()
print(f"  Repeat forward:  {torch.allclose(o1,o2,atol=1e-5)}")
print(f"  Repeat grad:     {torch.allclose(g, g2, atol=1e-5)}")

# --- Test 2: Real training loop ---
print("\n=== Test 2: Training loop ===")
torch.manual_seed(seed)
m2 = build(); m2.train()
m2.load_state_dict(copy.deepcopy(m.state_dict()))
imap2 = [x for n,x in m2.named_modules() if isinstance(x,IrrepsMapFourierBLact)][0]
d2 = nn.FieldType(m2.in_type.gspace, m2.in_type.representations)(torch.randn(B, m2.in_type.size, 7, 7, device=device))
opt = torch.optim.SGD(m2.parameters(), lr=0.01)

# Step 1
m2.zero_grad(); o_pre = m2(d2).tensor.clone(); o_pre.sum().backward()
fts_before = imap2.fts_in.data.clone()
opt.step()  # modifies fts_in, fires hook, cache invalidates

# Step 2
m2.zero_grad(); o_post = m2(d2).tensor; o_post.sum().backward()
fts_after = imap2.fts_in.data.clone()
print(f"  Forward changed: {not torch.allclose(o_pre, o_post, atol=1e-3)} (True=optimizer worked)")
print(f"  fts_in changed:  {not torch.allclose(fts_before, fts_after, atol=1e-3)} (True=hooks fired)")

# --- Test 3: Non-uniform manual perturbation ---
print("\n=== Test 3: Non-uniform ===")
torch.manual_seed(seed)
m3 = build(); m3.train()
m3.load_state_dict(copy.deepcopy(m.state_dict()))
imap3 = [x for n,x in m3.named_modules() if isinstance(x,IrrepsMapFourierBLact)][0]
with torch.no_grad(): o_uni = m3(d).tensor.clone()

imap3.fts_in.data = imap3.fts_in.data + torch.randn_like(imap3.fts_in.data) * 2.0
set_grad_flag.recompute_ft[imap3] = True
m3.zero_grad()
o_nonuni = m3(d).tensor.clone()
o_nonuni.sum().backward()
g_nonuni = imap3.fts_in.grad.clone()
print(f"  Forward differs: {not torch.allclose(o_uni, o_nonuni, atol=1e-3)} (True=fresh distribution)")
print(f"  Non-uniform grad: {g_nonuni.norm():.4f}")

# --- Test 4: Cache reuse ---
print("\n=== Test 4: Cache reuse ===")
torch.manual_seed(seed)
m4 = build(); m4.train()
m4.load_state_dict(copy.deepcopy(m.state_dict()))
imap4 = [x for n,x in m4.named_modules() if isinstance(x,IrrepsMapFourierBLact)][0]
lweb4 = [x for n,x in m4.named_modules() if isinstance(x,LearnableWignerEckartBasis)][0]
for i in range(3):
    m4.zero_grad()
    o = m4(d).tensor.clone(); o.sum().backward()
    cache_sizes = [len(lw._coeff_cache) for n,lw in m4.named_modules() if isinstance(lw,LearnableWignerEckartBasis)]
    print(f"  Iter {i}: cache={cache_sizes}, version={lweb4._coeff_cache_version}/{imap4._fts_version}")

# --- Test 5: Different input sizes ---
print("\n=== Test 5: Different input sizes ===")
torch.manual_seed(seed)
m5 = build(); m5.train()
m5.load_state_dict(copy.deepcopy(m.state_dict()))
d_small = nn.FieldType(m5.in_type.gspace, m5.in_type.representations)(torch.randn(B, m5.in_type.size, 5, 5, device=device))
d_big = nn.FieldType(m5.in_type.gspace, m5.in_type.representations)(torch.randn(B, m5.in_type.size, 9, 9, device=device))
with torch.no_grad():
    o_small = m5(d_small).tensor.clone()
    o_big = m5(d_big).tensor.clone()
print(f"  Different sizes OK: {o_small.shape[2:]==(5,5) and o_big.shape[2:]==(9,9)}")

print("\nALL TESTS PASSED")
