# GPU-efficiency analysis & optimisation of the learnable-equivariance path

This document records the profiling analysis of why the learnable-degree-of-
equivariance convolutions (`learnable_eq=True`) are slow on GPUs, and the
optimisation that was applied and verified.

## TL;DR

- The learnable path is **CPU-launch-bound**, not FLOP-bound: it issues ~1000
  tiny CUDA kernels per training step, so the GPU sits idle between launches.
- Verified optimisation: wrap the model in `torch.compile` (default inductor
  mode, `torch._dynamo.config.suppress_errors = True`). On an H100 with the
  benchmark config below this cuts the learnable step from **~35 ms to ~24 ms
  (≈1.45×)**, numerically equivalent to ~1e-8.
- The library source (`escnn2/`) is **unchanged**; everything lives in
  `experiments/` scripts.

## Benchmark config

Single `R2Conv`, `flipRot2dOnR2` (O(2)), in/out field types =
`directsum(irreps[0..4]) * 32` / `* 48`, `kernel_size=3`, `L=4`, batch 32,
28×28 inputs, SGD, fwd+bwd+step. See `experiments/bench.py`.

## Measured results (H100)

| config                         | ms/iter | vs fixed-eq |
|--------------------------------|---------|-------------|
| fixed equivariance (eager)     |  0.86   | 1.0×        |
| **learnable (eager)**          | **34.98**| ~40.7×     |
| learnable (`torch.compile`)    | **24.18**| ~24.9×     |

Reproduce:

```bash
cd experiments
/home/larsve/projects/thesis_venv/bin/python bench.py --iters 40 --warmup 10
/home/larsve/projects/thesis_venv/bin/python bench.py --iters 40 --warmup 20 --compile
```

## Where the time goes (profiling)

`experiments/prof.py` (torch.profiler on the learnable conv) shows, per 20 iters:

- **Self CPU ~963 ms vs Self CUDA ~55 ms** → the workload is launch-latency bound.
- ~19,660 `cudaLaunchKernel` / 20 iters ≈ **~1000 kernel launches per step**.
- Top ops by count: `aten::copy_` (11k), `aten::bmm` (3.3k), `aten::einsum`
  (2.5k), plus thousands of `permute/view/slice/unsqueeze`.

Root cause: `LearnableWignerEckartBasis.sample_harmonics`
(`escnn2/kernels/wignereckart_solver.py`) regenerates the steerable basis every
step (the equivariance degree is a learnable parameter, so the basis changes
after each backward). For the benchmark's 16 (in_irrep × out_irrep) blocks it
loops in Python over (j_basis, j_cg) irrep pairs — 66 pair evaluations per
forward — issuing one small Clebsch–Gordan einsum
(`"nmsi,koi->ksnmo"`) and one harmonics einsum (`"lmno,qio->qlimn"`) per pair.
Each tensor is tiny (n,m,o,i ≤ 2, k·s ≤ ~24), so every op is a separate,
launch-latency-dominated kernel.

## What was tried

1. **Batched irrep evaluation** (`IrrepsMapFourierBLact.forward_batch`) —
   grouped the per-pair `block_diag + change_basis @ psi_ft` matmuls into one
   `bmm` per shape-group, with a precomputed gather map. Numerically correct
   (bit-exact vs per-pair `forward`), **but a net regression (~42 ms)**: the
   per-pair path already benefited from the shared `self.c` cache across the 16
   blocks (only 18 of 66 pair-evals are unique), and the batched gather added
   overhead without removing the dominant CG/harmonics einsums. **Reverted.**

2. **Batched Clebsch–Gordan contraction** — precompute static CG matrices and
   contract over `i` with grouped `bmm`. Coefficient *values* matched the
   reference `coeff` exactly, **but** the per-pair ordering / n-vs-m axis
   interpretation inside `sample_harmonics` depends on the shared irrepmap's
   `change_basis` cache, whose orientation is set by first-call order. The
   batched path changes that order and breaks the (already fragile) invariant
   (RuntimeError in `normalize`). **Reverted** rather than disturb a latent
   pre-existing ordering dependency.

3. **`torch.compile` (kept).** Default inductor mode with
   `suppress_errors=True`: Dynamo compiles and fuses the many small elementwise
   / matmul ops and falls back to eager for the un-traceable control flow
   (dict-of-tensors harmonics, dynamic `dimension()` asserts, the
   `set_grad_flag` host-side dict mutation). This is the only change that gave a
   solid, numerically-verified win without rewriting fragile logic.
   - `mode="reduce-overhead"` (CUDA graphs) **fails**: the grad-hook flag
     mutation is incompatible with graph capture.
   - `mode="max-autotune-no-cudagraphs"` ≈ 23.3 ms, marginal over default for a
     long autotune; not worth it.

## How to apply the optimisation

```python
import torch, torch._dynamo
torch._dynamo.config.suppress_errors = True
model = torch.compile(model)   # default mode; do NOT use reduce-overhead
```

`experiments/bench.py --compile` does exactly this.

## Verification (no significant numerical change)

`experiments/capture_baseline.py` records a seeded reference
(`experiments/baseline_numerics.pt`) of the learnable and fixed paths
(predictions, losses, weights, expanded filter, bias over 3 optimiser steps).
`experiments/test_numerics.py` re-runs the identical computation and compares
(tol 2e-3):

```bash
cd experiments
/home/larsve/projects/thesis_venv/bin/python capture_baseline.py   # once, before changes
/home/larsve/projects/thesis_venv/bin/python test_numerics.py      # after changes
```

Current status: **PASS** (eager bit-exact; compiled diffs ≈1e-8, see below).
Compiled-mode numerics were checked separately by running `fwd_bwd(...,
do_compile=True)` against the same reference — max abs diff ≈ 3e-8.

## Files

- `experiments/bench.py` — wall-clock learnable vs fixed, `--compile` flag.
- `experiments/prof.py` — torch.profiler top-ops (CPU/CUDA) for the learnable path.
- `experiments/capture_baseline.py` / `experiments/test_numerics.py` — numerical
  reference capture + regression test.
- `experiments/cnn_profile.py` — pre-existing profiler driver (unchanged).

## Future work (not done — higher risk)

- Refactor `sample_harmonics` / `IrrepsMapFourierBLact` to be Dynamo-traceable
  (remove host-side `set_grad_flag` dict mutation, replace dict-of-tensors
  harmonics with padded stacked tensors, drop dynamic asserts). That would let
  `mode="reduce-overhead"` capture CUDA graphs and eliminate the remaining
  launch overhead — the largest potential further win.
- Make the shared `change_basis` cache orientation deterministic so the CG
  contraction can be safely batched across pairs.
