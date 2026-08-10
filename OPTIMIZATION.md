# Learnable Equivariance GPU Optimization Analysis

## Baseline Profile (H100, PyTorch 2.5.1, R2Conv O(2), kernel_size=3, L=4)

```
Learnable fwd+bwd:  44.4ms
  expand_parameters: 15.6ms
Regular fwd+bwd:    1.1ms
Slowdown vs regular: ~40x
```

## Architecture Analysis

### What happens per forward pass (learnable_eq=True)

1. **`get_fourier_transforms()`** — called once, runs FTSoftmaxNormalisation to convert learnable `fts_in` into a proper probability distribution `fts_out` (~1.1ms)
2. **`compute_harmonics()`** — radial basis sampling on the 9-point kernel grid (~0.7ms)
3. **`sample_harmonics()`** — across 16 `LearnableWignerEckartBasis` instances:
   - Each LWEB iterates over `js * _js_cg` irrep pairs
   - **66 total `coeff()` calls** per forward pass
   - Each `coeff()`: 1 `irrepmap()` call + 1 einsum `"nmsi,koi->ksnmo"`
   - Total: ~12.9ms spent on sample_harmonics alone

4. **Backward** — autograd traces through all 66 tiny operations → ~28ms

### Root Cause

**66 tiny CUDA kernel launches** for micro-einsum operations. The H100 GPU is severely underutilized — each kernel operates on matrices often <100 elements, and kernel launch overhead dominates.

## Optimization Attempted: Coeff Result Caching

Attempted to cache `coeff()` results keyed by a version counter (`_fts_version`) that increments when `fts_in` is updated by gradient descent.

### Why it did NOT work (correctly)

The `coeff()` method is called both during:
1. **`normalise_basis()`** — called at init time when model is on CPU
2. **`sample_harmonics()`** — called on every forward pass on GPU

**Problems encountered:**
- Cache populated during `__init__` on CPU → `model.cuda()` doesn't move dict-cached tensors → device mismatch
- After backward, `recompute_ft` flag is True, but `_fts_version` is unchanged → fwd+1 sees cache hit on stale tensors with freed autograd graph references → "Trying to backward through the graph a second time" RuntimeError
- Each LWEB shares the same `IrrepsMap` but has its own cache; stale detection must happen per-LWEB

The fundamental issue: autograd graph nodes inside cached tensors get freed after `.backward()`, making the cache invalid even when the underlying data hasn't changed. Reliably detecting this without false positives requires intercepting backward events.

## Remaining Optimization Opportunities

### Low-risk
1. **Pre-warm first forward** — the first forward after model creation does all the initial basis computation; could be done eagerly at init time

### Medium-risk
1. **Move `coeff()` computation into `get_fourier_transforms()`** — since all 66 coeff pairs share the same `IrrepsMap`, compute them all eagerly when `fts_out` is recomputed, store results as buffers so autograd handles them properly (no dict cache)

2. **Batch sampling across LWEBs** — the `SteerableKernelBasis._sample_direct_sum` loops over irreps_bases sequentially; could parallelize or fuse

### High-risk (major rewrite)
1. **Custom autograd function** for the entire `sample_harmonics` path — fuse forward and backward into minimal kernel launches

2. **CUDA kernel fusion** — write custom CUDA kernels for the block-diagonal multiplies in `irrepmap.forward()`

## Files Created

- `AGENTS.md` — repo architecture reference for future agents
- `OPTIMIZATION.md` — this file
- `experiments/profile_bottleneck.py` — profiling tool
- `experiments/verify_correctness.py` — correctness verification (for testing any future optimizations)
