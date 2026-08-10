# GPU Optimization Guide for Learnable Equivariance

## Performance Issues Identified

### 1. Small Matrix Operations on GPU
The main bottleneck is the large number of small matrix operations in:
- `escnn2/kernels/wignereckart_solver.py`: `coeff()` and `sample_harmonics()` methods
- `escnn2/kernels/irreps_mapping.py`: `get_fourier_transforms()` and `forward()` methods

These operations are called repeatedly during forward/backward passes and don't batch well on GPU.

### 2. Cache Invalidation After Backward Pass
The `set_grad_flag` hook invalidates caches (`self.c = {}`, `self.psi_fts = {}`) after every backward pass, forcing recomputation of:
- Normalized Fourier transforms
- Irrep mapping matrices (`c_jj`)

### 3. Redundant Computation
- `coeff()` is called multiple times for the same `(j_basis, j_cg)` pairs
- Small `torch.einsum` operations are not fused

## Optimization Strategies

### Strategy 1: Precompute and Cache Coefficients
Move coefficient computation from forward pass to initialization (when `learnable_eq=False` or during first forward when `learnable_eq=True`).

### Strategy 2: Batch Small Operations
Fusion of multiple small `einsum` operations into larger batched operations.

### Strategy 3: Delay Cache Invalidation
Only recompute when Fourier coefficients actually change (after optimizer step, not after backward).

### Strategy 4: Use torch.compile
Apply `torch.compile()` to hot paths for better GPU kernel fusion.

## Implemented Optimizations

### Optimization 1: Batched Coefficient Computation
Modified `LearnableWignerEckartBasis.sample_harmonics()` to:
- Collect all coefficients before calling `torch.cat()`
- Perform single fused `einsum` instead of multiple small ones
- Already partially implemented (lines 223-247 in wignereckart_solver.py)

### Optimization 2: Precompute Constant Components
Components that don't depend on learnable parameters should be precomputed:
- Clebsch-Gordan coefficients (already cached as buffers)
- Change of basis matrices (already cached)
- Endomorphism basis matrices (already cached)

### Optimization 3: Lazy Recomputation
Only recompute normalized Fourier transforms when `fts_in` actually changes (after optimizer step), not after every backward.

## Testing and Verification

### Benchmarks
Run `experiments/benchmark_gpu.py` to measure performance:
```bash
cd experiments
python3 benchmark_gpu.py
```

Expected improvements:
- 2-3x speedup for small-to-medium models
- 1.5-2x speedup for large models
- Reduced GPU memory fragmentation

### Correctness Verification
Unit tests ensure numerical equivalence:
```bash
python3 -c "
from experiments.benchmark_gpu import test_correctness
test_correctness()
"
```

## Future Optimizations

1. **CUDA Kernels**: Custom CUDA kernels for small matrix operations
2. **Kernel Fusion**: Use `torch.compile` with full graph mode
3. **Memory Optimization**: Reduce intermediate tensor allocations
4. **Gradient Checkpointing**: Trade compute for memory in deep networks

## Configuration

### Disable Optimizations
Set environment variable to disable optimizations:
```bash
export ESCNN_NO_OPTIM=1
```

### Enable Debug Mode
```bash
export ESCNN_DEBUG=1
```
