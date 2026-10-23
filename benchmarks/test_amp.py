"""Mixed precision (torch.autocast) correctness of the learnable-equivariance path.

    cd benchmarks
    python test_amp.py                     # cnn2d, cnn2d_c8, cnn3d
    python test_amp.py --net cnn2d --train-steps 0

The per-layer likelihood sub-path

    fts_in -> softmax normalisation -> fts_out, activation.z, activation.identity_val
           -> basis (FusedLinearBasis, or the coeff-level map _CoeffFusionMixin._coeff_flat)

must stay float32 under autocast: these networks amplify float32 roundoff in
fts_in ~1000x in the gradients, and identity_val = L[e] - max(L) is a cancellation,
so a bf16/fp16 round trip through this path destroys exactly the quantities that
the KL and alignment losses are built from. The conv trunk itself may run in half
precision; that is the point of AMP.

For every network in bench_network.NETS this checks:

1. dtypes under bf16 and fp16 autocast (fp16 with a GradScaler): fts_out, z,
   identity_val, the KL terms, the coeff-level map and the basis-level map output
   are float32; fts_in.grad is float32 and finite; the loss is finite. The dtype
   of the expanded conv filters is recorded (INFO), not required.
2. precision vs a pure-fp32 run from the same state: the forward-only likelihood
   quantities (depend only on fts_in) and the gradient of the *auxiliary* loss
   (KL + alignment, which touches only the likelihood path) w.r.t. fts_in must
   match fp32 to near-roundoff. The full fts_in.grad also flows through the
   half-precision trunk, so it legitimately differs; it is reported as INFO.
3. a short bf16-autocast Adam run: the loss stays finite and every fts_in moves
   (i.e. the likelihoods still train).

Exit code 0 iff every check passes.
"""

import argparse
import math
import sys
from collections import defaultdict

import torch
from torch.amp.grad_scaler import GradScaler

import common  # noqa: F401  (sets up sys.path)
import escnn2.basissampler_singleblock as sbs
import escnn2.fused_basis as fb
import escnn2.kernels.fouriernonliniearity as fnl
import escnn2.kernels.wignereckart_solver as wes
import escnn2.rd_convolution as rdc
from bench_network import NETS
from escnn2.kernels.irreps_mapping import IrrepsMapFourierBLact, _RECOMPUTE_FT
from test_network_equivalence import aux_losses

# The fp32 reference must be real fp32 (no TF32), and deterministic so that the
# reference is not itself noisy (cuDNN's 3D conv backward uses atomics otherwise).
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# --- Thresholds --------------------------------------------------------------
# Forward likelihood quantities (fts_out, z, identity_val, KL terms). If the path is
# guarded, autocast runs exactly the same fp32 ops as the reference, so the error is
# at most a few ulps of fp32 (eps 1.2e-7) times the small condition number of a
# 10-35 point softmax + least-squares projection. Unguarded, the bf16 matmul A @ x
# alone has eps 7.8e-3 (fp16: 9.8e-4), giving ~1e-3..1e-2. 1e-5 sits two decades
# above the guarded case and two below the unguarded one.
TOL_FWD = 1e-5
# Gradient of the auxiliary (KL + alignment) loss w.r.t. fts_in: the same small fp32
# graph, one more transpose-matmul. Backward through max/softmax loses at most one
# more decade, so 1e-4; unguarded it is ~1e-2.
TOL_AUX_GRAD = 1e-4
# identity_val is a difference L[e] - max(L) of logits that are O(1); judging its
# error relative to its own (possibly ~0, exactly 0 at ties) value would be noise
# against noise, so errors are measured relative to max(|value|, this floor), i.e.
# against the logit scale.
IDV_FLOOR = 1e-2
# Smoke run: Adam moves every parameter by ~lr per step from step 1, so after 20
# steps at lr 1e-2 fts_in should move by O(0.1); 1e-4 only catches "did not move".
MIN_FTS_MOVE = 1e-4

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}


# --- Instrumentation (test-side wrappers; escnn2/ is not modified) -----------
_REC = defaultdict(set)


def _wrap(cls, name, tag, pick):
    orig = getattr(cls, name)

    def wrapper(self, *a, **k):
        out = orig(self, *a, **k)
        t = pick(out)
        if isinstance(t, torch.Tensor):
            _REC[tag].add(t.dtype)
        return out

    setattr(cls, name, wrapper)


_wrap(rdc._RdConv, "expand_parameters", "filter", lambda out: out[0])
_wrap(fb.FusedLinearBasis, "__call__", "basis-level map", lambda out: out)
_wrap(wes._CoeffFusionMixin, "_coeff_flat", "coeff-level map", lambda out: out)


# --- Helpers ------------------------------------------------------------------
def rel(a, b, floor=0.0):
    a, b = a.detach().double(), b.detach().double()
    scale = max(a.abs().max().item(), b.abs().max().item(), floor, 1e-30)
    return (a - b).abs().max().item() / scale


def finite(t):
    return bool(torch.isfinite(torch.as_tensor(t).detach().float()).all())


def force_refresh(irrepmaps):
    # load_state_dict writes fts_in in place without firing the dirty hook.
    for im in irrepmaps:
        _RECOMPUTE_FT[im] = True


def run_once(model, irrepmaps, x, labels, dtype=None, scaler=None):
    """One forward + backward. dtype None = pure fp32. Returns a dict of results."""
    _REC.clear()
    model.zero_grad(set_to_none=True)
    force_refresh(irrepmaps)
    torch.manual_seed(1)
    ctx = (torch.autocast("cuda", dtype=dtype) if dtype is not None
           else torch.autocast("cuda", enabled=False))
    with ctx:
        out = model(x)
        out = out[0] if isinstance(out, tuple) else out
        out = out.tensor if hasattr(out, "tensor") else out
        task = torch.nn.functional.cross_entropy(out, labels)
        kl, kl_u, shift = aux_losses(irrepmaps)
        aux = 0.3 * kl + 0.2 * kl_u + 0.5 * shift
        loss = task + aux
    fts = [im.fts_in for im in irrepmaps]
    aux_grad = torch.autograd.grad(aux, fts, retain_graph=True, allow_unused=True)
    aux_grad = [g if g is not None else torch.zeros_like(p) for g, p in zip(aux_grad, fts)]
    if scaler is not None:
        scaler.scale(loss).backward()
        inv = 1.0 / scaler.get_scale()
        grads = [None if p.grad is None else p.grad * inv for p in fts]
    else:
        loss.backward()
        grads = [None if p.grad is None else p.grad.clone() for p in fts]
    return dict(
        loss=loss.detach().float(),
        kl=[torch.as_tensor(v).detach() for v in (kl, kl_u, shift)],
        fts_out=[im.fts_out.detach().clone() for im in irrepmaps],
        z=[im.activation.z.detach().clone() for im in irrepmaps],
        idv=[im.activation.identity_val.detach().clone() for im in irrepmaps],
        aux_grad=[g.detach() for g in aux_grad],
        grad=grads,
        rec={k: sorted(str(d).replace("torch.", "") for d in v) for k, v in _REC.items()},
    )


class Checker:
    def __init__(self):
        self.ok = True

    def __call__(self, cond, label, detail=""):
        print(f"    [{'PASS' if cond else 'FAIL'}] {label}{(': ' + detail) if detail else ''}")
        self.ok &= bool(cond)

    @staticmethod
    def info(label, detail):
        print(f"    [INFO] {label}: {detail}")


def check_run(r, ref, chk):
    # 1. dtypes / finiteness
    chk.info("filter dtype", ",".join(r["rec"].get("filter", ["<not called>"])))
    for q in ("fts_out", "z", "idv"):
        bad = sorted({str(t.dtype) for t in r[q] if t.dtype != torch.float32})
        chk(not bad, f"{q} float32", "dtypes " + str(bad) if bad else "")
    kl_bad = [str(t.dtype) for t in r["kl"] if t.dtype != torch.float32]
    # Weak check: kl_divergence's `@` dots may run in half precision and still
    # come out float32 after `- z` promotes them; the precision check below
    # is the one that sees that.
    chk(not kl_bad, "KL / KL-uniform / alignment terms float32",
        f"dtypes {kl_bad}" if kl_bad else "")
    for tag in ("coeff-level map", "basis-level map"):
        if tag in r["rec"]:
            ds = r["rec"][tag]
            chk(ds == ["float32"], f"{tag} output float32", f"dtypes {ds}")
        else:
            chk.info(tag, "not used by this net")
    missing = [i for i, g in enumerate(r["grad"]) if g is None]
    chk(not missing, "every fts_in has a gradient",
        f"missing for {len(missing)}" if missing else "")
    gd = sorted({str(g.dtype).replace("torch.", "") for g in r["grad"] if g is not None})
    chk(gd == ["float32"], "fts_in.grad float32", str(gd))
    chk(all(finite(g) for g in r["grad"] if g is not None), "fts_in.grad finite")
    chk(finite(r["loss"]), "loss finite", f"{r['loss'].item():.6g}")

    # 2. precision vs fp32
    e = {
        "fts_out": max(rel(a, b) for a, b in zip(r["fts_out"], ref["fts_out"])),
        "z": max(rel(a, b) for a, b in zip(r["z"], ref["z"])),
        "identity_val": max(rel(a, b, IDV_FLOOR) for a, b in zip(r["idv"], ref["idv"])),
        "KL terms": max(rel(a.float(), b.float(), IDV_FLOOR) for a, b in zip(r["kl"], ref["kl"])),
    }
    for q, v in e.items():
        hint = ("  <- IrrepsMapFourierBLact.kl_divergence's `@` dot products run under autocast"
                if q == "KL terms" and v > TOL_FWD else "")
        chk(v <= TOL_FWD, f"{q} vs fp32", f"rel err {v:.2e} (tol {TOL_FWD:.0e}){hint}")
    ea = max(rel(a.float(), b) for a, b in zip(r["aux_grad"], ref["aux_grad"]))
    chk(ea <= TOL_AUX_GRAD, "d(KL+align)/d fts_in vs fp32",
        f"rel err {ea:.2e} (tol {TOL_AUX_GRAD:.0e})")
    eg = max(rel(a.float(), b) for a, b in zip(r["grad"], ref["grad"])
             if a is not None and b is not None)
    chk.info("full fts_in.grad vs fp32 (includes the half-precision trunk)", f"rel err {eg:.2e}")
    chk.info("loss vs fp32", f"rel err {rel(r['loss'], ref['loss']):.2e}")


def _bases(model):
    """Every learnable sampler's basis on its conv's grid. (Not the filters: the
    weights x basis contraction is the conv weight and legitimately runs in half
    precision under autocast.)"""
    from escnn2.rd_convolution import _RdConv
    out = []
    for c in model.modules():
        if isinstance(c, _RdConv) and isinstance(c.grid, torch.Tensor):
            for m in c._basisexpansion.modules():
                if isinstance(m, sbs.SingleBlockBasisSampler) and m._irrepmaps:
                    out.append(m(c.grid).detach().clone())
    return out


def check_maps_built_under_autocast(model, x, chk):
    from escnn2.kernels.wignereckart_solver import _CoeffFusionMixin
    force_refresh(get_irrepmaps_of(model))
    with torch.autocast("cuda", dtype=torch.float16):
        model(x)                              # lazy builds happen here, under autocast
        f_amp = _bases(model)
    samplers = [m for m in model.modules() if isinstance(m, sbs.SingleBlockBasisSampler) and m._irrepmaps]
    n_ds = sum(getattr(m, "_fused_ds", None) not in (None, False) for m in samplers)
    n_bl = sum(getattr(m, "_fused", None) not in (None, False) for m in samplers)
    # rebuild every fused map in fp32
    for m in samplers:
        m._fused, m._fused_ds = None, None
    for m in model.modules():
        if isinstance(m, _CoeffFusionMixin):
            m._coeff_map = None
    force_refresh(get_irrepmaps_of(model))
    f_ref = _bases(model)
    err = max(rel(a.float(), b.float()) for a, b in zip(f_amp, f_ref))
    print(f"  -- fused maps built under fp16 autocast vs rebuilt in fp32"
          f" ({n_bl} basis-level, {n_ds} direct-sum, {len(samplers) - n_bl - n_ds} other)")
    chk(all(f.dtype == torch.float32 for f in f_amp), "bases sampled under autocast are float32")
    chk(n_bl + n_ds == len(samplers), "every sampler fused under autocast (no fallback)")
    chk(err < 1e-5, "bases identical to fp32-built maps", f"rel err {err:.1e} (tol 1e-5)")


def get_irrepmaps_of(model):
    return list({id(m): m for m in model.modules() if isinstance(m, IrrepsMapFourierBLact)}.values())


def check_net(net, batch, train_steps, chk, norms):
    builder, shape = NETS[net]
    if batch:
        shape = (batch, *shape[1:])
    torch.manual_seed(0)
    # Unique `iteration` per build (see bench_network.NETS).
    model = builder(True, 70 + list(NETS).index(net)).cuda().train()
    irrepmaps = list({id(m): m for m in model.modules()
                      if isinstance(m, IrrepsMapFourierBLact)}.values())
    # Non-uniform starting likelihood: at uniform init identity_val is an exact tie
    # and the comparison would be trivially easy.
    with torch.no_grad():
        for im in irrepmaps:
            im.fts_in.add_(0.3 * torch.randn_like(im.fts_in))
    x = torch.randn(*shape, device="cuda")
    labels = torch.randint(0, 10, (shape[0],), device="cuda")
    state0 = {k: v.clone() for k, v in model.state_dict().items()}
    print(f"\n=== {net}: {len(irrepmaps)} likelihoods, input {tuple(shape)} ===")

    # 0. Fused maps first built under autocast must equal maps built in fp32.
    # The maps are measured lazily on the first forward; under autocast that once
    # baked fp16 rounding into constant maps for the rest of training (and made the
    # direct-sum self-check decline, falling back to the slow path).
    check_maps_built_under_autocast(model, x, chk)

    for norm in norms:
        # FUSE_NORMALISATION=False routes through FTSoftmaxNormalisation._normalise_reference
        # (plain autograd) instead of _BatchedFTSoftmaxFn; both must be guarded.
        fnl.FUSE_NORMALISATION = norm == "fused"
        model.load_state_dict(state0)
        ref = run_once(model, irrepmaps, x, labels)
        chk.info(f"[{norm} normalisation] fp32 reference dtypes", str(ref["rec"]))
        for name, dtype in DTYPES.items():
            model.load_state_dict(state0)
            # init_scale 2^10, not the default 2^16: the 3D net's fts_in gradients reach ~10, which
            # times 2^16 overflows fp16 everywhere (GradScaler would skip that step and lower the scale)
            scaler = GradScaler("cuda", init_scale=2.0 ** 10) if dtype == torch.float16 else None
            r = run_once(model, irrepmaps, x, labels, dtype, scaler)
            print(f"  -- [{norm} normalisation] autocast {name}{' + GradScaler' if scaler else ''}")
            check_run(r, ref, chk)
    fnl.FUSE_NORMALISATION = True

    # 3. bf16 training smoke run
    if train_steps:
        model.load_state_dict(state0)
        force_refresh(irrepmaps)
        start = [im.fts_in.detach().clone() for im in irrepmaps]
        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        losses = []
        for _ in range(train_steps):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(x)
                out = out[0] if isinstance(out, tuple) else out
                out = out.tensor if hasattr(out, "tensor") else out
                kl, kl_u, shift = aux_losses(irrepmaps)
                loss = (torch.nn.functional.cross_entropy(out, labels)
                        + 0.3 * kl + 0.2 * kl_u + 0.5 * shift)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        moved = [(im.fts_in.detach() - s).abs().max().item() for im, s in zip(irrepmaps, start)]
        print(f"  -- bf16 Adam smoke run, {train_steps} steps")
        chk(all(math.isfinite(v) for v in losses), "loss finite every step",
            f"{losses[0]:.4g} -> {losses[-1]:.4g}")
        chk(min(moved) > MIN_FTS_MOVE, "every fts_in moved",
            f"min/max |delta| {min(moved):.2e}/{max(moved):.2e}")

    del model
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", nargs="*", default=list(NETS))
    ap.add_argument("--batch", type=int, default=None, help="override the batch size")
    ap.add_argument("--train-steps", type=int, default=20)
    ap.add_argument("--norm", choices=["both", "fused", "reference"], default="both",
                    help="which normalisation implementation(s) to check under autocast")
    args = ap.parse_args()
    norms = ["fused", "reference"] if args.norm == "both" else [args.norm]
    # Default production configuration: everything fused.
    sbs.FUSE_LEARNABLE_BASIS = wes.FUSE_COEFF = fnl.FUSE_NORMALISATION = True
    chk = Checker()
    for net in args.net:
        check_net(net, args.batch, args.train_steps, chk, norms)
    print("\nPASS" if chk.ok else "\nFAIL")
    return 0 if chk.ok else 1


if __name__ == "__main__":
    sys.exit(main())
