"""Mixed precision (torch.autocast) correctness of the learnable-equivariance path (CUDA only).
Port of benchmarks/test_amp.py.

The likelihood path (fts_in -> normalisation -> fts_out, z, identity_val -> basis maps) must stay float32
under autocast; the conv trunk may run in half precision. For every network in bench_network.NETS:

0. fused maps first built under fp16 autocast equal maps built in fp32
1. under bf16 and fp16 (+ GradScaler), fused and reference normalisation: fts_out, z, identity_val, the KL
   terms and the fused maps' outputs are float32; fts_in.grad is float32, finite and present; the loss is finite
2. vs a pure-fp32 run from the same state: the likelihood quantities and d(KL + alignment)/d fts_in match
3. a short bf16 Adam run: the loss stays finite and every fts_in moves
"""

import math
from collections import defaultdict

import pytest
import torch
from torch.amp.grad_scaler import GradScaler

import escnn2.basissampler_singleblock as sbs
import escnn2.fused_basis as fb
import escnn2.kernels.fouriernonliniearity as fnl
import escnn2.kernels.wignereckart_solver as wes
import escnn2.rd_convolution as rdc
from bench_network import NETS
from escnn2.kernels.irreps_mapping import _RECOMPUTE_FT
from _helpers import aux_losses, maps_of, new_iteration

pytestmark = [pytest.mark.cuda, pytest.mark.slow]

TOL_FWD = 1e-5        # guarded: a few fp32 ulps; unguarded bf16 / fp16 would give ~1e-3..1e-2
TOL_AUX_GRAD = 1e-4
IDV_FLOOR = 1e-2      # identity_val is ~0 near uniform: compare it against this scale
MIN_FTS_MOVE = 1e-4
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}


@pytest.fixture
def dtype_log(monkeypatch):
    """Record the dtypes the filter expansion and the fused maps return (wrappers, escnn2 unmodified)."""
    log = defaultdict(set)

    def wrap(cls, name, tag, pick):
        orig = getattr(cls, name)

        def wrapper(self, *a, **k):
            out = orig(self, *a, **k)
            t = pick(out)
            if isinstance(t, torch.Tensor):
                log[tag].add(t.dtype)
            return out

        monkeypatch.setattr(cls, name, wrapper)

    wrap(rdc._RdConv, "expand_parameters", "filter", lambda out: out[0])
    wrap(fb.FusedLinearBasis, "__call__", "basis-level map", lambda out: out)
    wrap(wes._CoeffFusionMixin, "_coeff_flat", "coeff-level map", lambda out: out)
    return log


@pytest.fixture(autouse=True)
def deterministic(monkeypatch):
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", True)
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", False)


def rel(a, b, floor=0.0):
    a, b = a.detach().double(), b.detach().double()
    return (a - b).abs().max().item() / max(a.abs().max().item(), b.abs().max().item(), floor, 1e-30)


def finite(t):
    return bool(torch.isfinite(torch.as_tensor(t).detach().float()).all())


def force_refresh(irrepmaps):
    for im in irrepmaps:      # load_state_dict writes fts_in in place without firing the dirty hook
        _RECOMPUTE_FT[im] = True


def run_once(model, irrepmaps, x, labels, log, dtype=None, scaler=None):
    """One forward + backward; dtype None = pure fp32."""
    log.clear()
    model.zero_grad(set_to_none=True)
    force_refresh(irrepmaps)
    torch.manual_seed(1)
    ctx = torch.autocast("cuda", dtype=dtype) if dtype is not None else torch.autocast("cuda", enabled=False)
    with ctx:
        out = model(x)
        out = out[0] if isinstance(out, tuple) else out
        out = out.tensor if hasattr(out, "tensor") else out
        kl, kl_u, shift = aux_losses(irrepmaps)
        aux = 0.3 * kl + 0.2 * kl_u + 0.5 * shift
        loss = torch.nn.functional.cross_entropy(out, labels) + aux
    fts = [im.fts_in for im in irrepmaps]
    aux_grad = torch.autograd.grad(aux, fts, retain_graph=True, allow_unused=True)
    aux_grad = [g if g is not None else torch.zeros_like(p) for g, p in zip(aux_grad, fts)]
    if scaler is not None:
        scaler.scale(loss).backward()
        grads = [None if p.grad is None else p.grad / scaler.get_scale() for p in fts]
    else:
        loss.backward()
        grads = [None if p.grad is None else p.grad.clone() for p in fts]
    return dict(loss=loss.detach().float(), kl=[torch.as_tensor(v).detach() for v in (kl, kl_u, shift)],
                fts_out=[im.fts_out.detach().clone() for im in irrepmaps],
                z=[im.activation.z.detach().clone() for im in irrepmaps],
                idv=[im.activation.identity_val.detach().clone() for im in irrepmaps],
                aux_grad=[g.detach() for g in aux_grad], grad=grads,
                rec={k: sorted(str(d).replace("torch.", "") for d in v) for k, v in log.items()})


@pytest.fixture(params=list(NETS))
def net(request):
    builder, shape = NETS[request.param]
    torch.manual_seed(0)
    model = builder(True, new_iteration()).cuda().train()
    irrepmaps = maps_of(model)
    with torch.no_grad():       # non-uniform: at uniform init identity_val is an exact tie
        for im in irrepmaps:
            im.fts_in.add_(0.3 * torch.randn_like(im.fts_in))
    x = torch.randn(*shape, device="cuda")
    labels = torch.randint(0, 10, (shape[0],), device="cuda")
    state0 = {k: v.clone() for k, v in model.state_dict().items()}
    return model, irrepmaps, x, labels, state0


def test_maps_built_under_autocast(net):
    """The maps are measured lazily on the first forward; under autocast that once baked fp16 rounding into them."""
    model, irrepmaps, x, _, _ = net
    from escnn2.rd_convolution import _RdConv

    def bases():
        out = []
        for c in model.modules():
            if isinstance(c, _RdConv) and isinstance(c.grid, torch.Tensor):
                for m in c._basisexpansion.modules():
                    if isinstance(m, sbs.SingleBlockBasisSampler) and m._irrepmaps:
                        out.append(m(c.grid).detach().clone())
        return out

    force_refresh(irrepmaps)
    with torch.autocast("cuda", dtype=torch.float16):
        model(x)
        f_amp = bases()
    samplers = [m for m in model.modules() if isinstance(m, sbs.SingleBlockBasisSampler) and m._irrepmaps]
    n_fused = sum(getattr(m, "_fused", None) not in (None, False) or getattr(m, "_fused_ds", None) not in (None, False)
                  for m in samplers)
    for m in samplers:
        m._fused, m._fused_ds = None, None
    for m in model.modules():
        if isinstance(m, wes._CoeffFusionMixin):
            m._coeff_map = None
    force_refresh(irrepmaps)
    f_ref = bases()
    assert all(f.dtype == torch.float32 for f in f_amp), "bases sampled under autocast are float32"
    assert n_fused == len(samplers), "every sampler fused under autocast (no fallback)"
    assert max(rel(a.float(), b.float()) for a, b in zip(f_amp, f_ref)) < 1e-5


@pytest.mark.parametrize("dtype", list(DTYPES))
@pytest.mark.parametrize("norm", ["fused", "reference"])
def test_likelihood_path_float32(net, norm, dtype, dtype_log):
    model, irrepmaps, x, labels, state0 = net
    fnl.FUSE_NORMALISATION = norm == "fused"
    model.load_state_dict(state0)
    ref = run_once(model, irrepmaps, x, labels, dtype_log)
    model.load_state_dict(state0)
    # init_scale 2^10: the 3D net's fts_in gradients reach ~10, which times 2^16 overflows fp16
    scaler = GradScaler("cuda", init_scale=2.0 ** 10) if dtype == "fp16" else None
    r = run_once(model, irrepmaps, x, labels, dtype_log, DTYPES[dtype], scaler)

    for q in ("fts_out", "z", "idv"):
        assert all(t.dtype == torch.float32 for t in r[q]), f"{q} float32"
    assert all(t.dtype == torch.float32 for t in r["kl"]), "KL / KL-uniform / alignment terms float32"
    for tag in ("coeff-level map", "basis-level map"):
        if tag in r["rec"]:
            assert r["rec"][tag] == ["float32"], f"{tag} output"
    assert all(g is not None for g in r["grad"]), "every fts_in has a gradient"
    assert all(g.dtype == torch.float32 and finite(g) for g in r["grad"]), "fts_in.grad float32 and finite"
    assert finite(r["loss"])

    errs = {"fts_out": max(rel(a, b) for a, b in zip(r["fts_out"], ref["fts_out"])),
            "z": max(rel(a, b) for a, b in zip(r["z"], ref["z"])),
            "identity_val": max(rel(a, b, IDV_FLOOR) for a, b in zip(r["idv"], ref["idv"])),
            "KL terms": max(rel(a.float(), b.float(), IDV_FLOOR) for a, b in zip(r["kl"], ref["kl"]))}
    assert max(errs.values()) <= TOL_FWD, errs
    ea = max(rel(a.float(), b) for a, b in zip(r["aux_grad"], ref["aux_grad"]))
    assert ea <= TOL_AUX_GRAD, f"d(KL+align)/d fts_in vs fp32: {ea:.2e}"


def test_bf16_training(net):
    model, irrepmaps, x, labels, state0 = net
    model.load_state_dict(state0)
    force_refresh(irrepmaps)
    start = [im.fts_in.detach().clone() for im in irrepmaps]
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    losses = []
    for _ in range(20):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(x)
            out = out[0] if isinstance(out, tuple) else out
            out = out.tensor if hasattr(out, "tensor") else out
            kl, kl_u, shift = aux_losses(irrepmaps)
            loss = torch.nn.functional.cross_entropy(out, labels) + 0.3 * kl + 0.2 * kl_u + 0.5 * shift
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert all(math.isfinite(v) for v in losses)
    assert min((im.fts_in.detach() - s).abs().max().item() for im, s in zip(irrepmaps, start)) > MIN_FTS_MOVE
