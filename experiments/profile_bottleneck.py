"""GPU profiling: time each phase of learnable R2Conv forward+backward with code insertion."""
import sys, time, torch
sys.path.append("..")
from escnn import nn, group
from escnn2.r2convolution import R2Conv
from escnn2 import gspaces
from escnn2.kernels.irreps_mapping import IrrepsMapFourierBLact, set_grad_flag

torch.set_float32_matmul_precision("high")

act = gspaces.flipRot2dOnR2(N=-1)
in_type = nn.FieldType(
    act, [group.directsum([act.irreps[i] for i in range(4)])] * 32
)
out_type = nn.FieldType(
    act, [group.directsum([act.irreps[i] for i in range(4)])] * 48
)

model = R2Conv(in_type, out_type, kernel_size=3, learnable_eq=True,
               stride=1, padding=1, bias=False, L=4).cuda()
model.train()
model_reg = R2Conv(in_type, out_type, kernel_size=3, learnable_eq=False,
                   stride=1, padding=1, bias=False).cuda()
model_reg.train()

B, N = 32, 30
data = in_type(torch.randn(B, in_type.size, 28, 28, device="cuda"))

def sync_time(fn):
    fn()  # warmup
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(N):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / N

# Expand parameters
t_expand = sync_time(lambda: model.expand_parameters())
print(f"expand_parameters:      {t_expand*1000:.1f}ms")

# Full forward
t_fwd = sync_time(lambda: model(data))
print(f"forward (total):         {t_fwd*1000:.1f}ms")

# Full forward+backward
def fwd_bwd():
    model.zero_grad()
    out = model(data)
    out.tensor.sum().backward()
t_fwd_bwd = sync_time(fwd_bwd)
print(f"forward+backward:        {t_fwd_bwd*1000:.1f}ms")

# Regular conv fwd+bwd
def fwd_bwd_reg():
    model_reg.zero_grad()
    out = model_reg(data)
    out.tensor.sum().backward()
t_reg = sync_time(fwd_bwd_reg)
print(f"\nRegular fwd+bwd:         {t_reg*1000:.1f}ms")
print(f"Slowdown:                 {t_fwd_bwd/t_reg:.1f}x")

# Now break down expand_parameters by instrumenting the inner calls
bexp = model._basisexpansion
io_pair = bexp._representations_pairs[0]
sampler = [c for c in bexp.children()][0]
steerable_basis = sampler.basis

# Time compute_harmonics via steerable_basis (using original approach)
original_compute = steerable_basis.compute_harmonics
# Need a CPU grid since radial basis has CPU buffers
grid_cpu = model.grid[:1].cpu().numpy()
harmonics_cpu = steerable_basis.compute_harmonics(grid_cpu)  # warmup

t_harm = sync_time(lambda: steerable_basis.compute_harmonics(grid_cpu))
print(f"\ncompute_harmonics:       {t_harm*1000:.1f}ms")

# Time sample_harmonics on GPU (harmonics need to be on GPU since data is)
harmonics_gpu = {k: v.cuda() for k, v in harmonics_cpu.items()}
t_samph = sync_time(lambda: steerable_basis.sample_harmonics(harmonics_gpu))
print(f"sample_harmonics:        {t_samph*1000:.1f}ms")
print(f"total SKB.sample:        {(t_harm+t_samph)*1000:.1f}ms")

# Break out: time per LearnableWignerEckartBasis.sample_harmonics
from escnn2.kernels.wignereckart_solver import LearnableWignerEckartBasis
lwebs = [(k, v) for k, v in steerable_basis.irreps_bases.items()
         if isinstance(v, LearnableWignerEckartBasis)]

# Time the biggest LWEB
_, big_lweb = lwebs[5]  # one with 3 js_cg entries
my_h = {j: harmonics_gpu[j] for j in big_lweb.js if j in harmonics_gpu}
t_lweb_sh = sync_time(lambda: big_lweb.sample_harmonics(my_h))
print(f"\nBiggest LWEB.sample_harmonics: {t_lweb_sh*1000:.1f}ms")
print(f"  in={big_lweb.in_irrep.id}, out={big_lweb.out_irrep.id}, js_cg={[j[0] for j in big_lweb._js_cg]}")

# Time all LWEB sample_harmonics separately
total_lweb = 0
for _, lweb in lwebs:
    my_h = {j: harmonics_gpu[j] for j in lweb.js if j in harmonics_gpu}
    t = sync_time(lambda: lweb.sample_harmonics(my_h))
    total_lweb += t
print(f"Sum of all LWEB.sample_harmonics: {total_lweb*1000:.1f}ms")

# Time FT normalisation (get_fourier_transforms)
imap = [m for m in model.modules() if isinstance(m, IrrepsMapFourierBLact)][0]
irr_list = [imap.group.irrep(*irr) for irr in imap.out_irreps]
def ft_norm():
    set_grad_flag.recompute_ft[imap] = True
    imap.get_fourier_transforms(irr_list)
t_ft = sync_time(ft_norm)
print(f"\nFT normalisation:        {t_ft*1000:.1f}ms")

# Count and time coeff calls
def all_coeffs(lweb):
    n = 0
    for b_basis in range(len(lweb.js)):
        for b_cg in range(len(lweb._js_cg)):
            if (lweb.js[b_basis], lweb._js_cg[b_cg][0]) not in lweb._empty_c:
                lweb.coeff(b_basis, b_cg)
                n += 1
    return n

# Time coeff for all LWEBs on GPU
def all_lweb_coeffs():
    for _, lweb in lwebs:
        all_coeffs(lweb)
t_c = sync_time(all_lweb_coeffs)
total_coeff_calls = sum(all_coeffs(lweb) for _, lweb in lwebs) // N  # divide out the loop
print(f"All coeff calls (x{total_coeff_calls}): {t_c*1000:.1f}ms")

print(f"\n=== SUMMARY ===")
print(f"expand_parameters:      {t_expand*1000:.1f}ms")
print(f"  FT normalisation:     {t_ft*1000:.1f}ms")
print(f"  compute_harmonics:    {t_harm*1000:.1f}ms")
print(f"  sample_harmonics:     {t_samph*1000:.1f}ms")
print(f"  einsum contract:      {(t_expand - t_harm - t_samph)*1000:.1f}ms")
print(f"forward (conv2d):       {(t_fwd - t_expand)*1000:.1f}ms")
print(f"backward:               {(t_fwd_bwd - t_fwd)*1000:.1f}ms")
