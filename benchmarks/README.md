# GPU efficiency of the learnable degree of equivariance

Working log for the optimisation of the learnable-equivariance path (the
`learnable_eq=True` route through `escnn2/`). It records the diagnosis, what was
changed, the measured effect, how correctness was verified, and where to pick the
work up next.

All numbers below were measured on one **NVIDIA H100 (95 GB)**, PyTorch 2.5.1+cu124,
using the venv at `/home/larsve/projects/thesis_venv`.

---

## 1. Headline result

A full training iteration (forward + backward + optimizer step) of the project's own
`SteerableCNN` / `SteerableCNN3D`, learnable vs. fixed equivariance:

| network | fixed equivariance | learnable **before** | learnable **after** | speedup | overhead vs fixed |
|---|---|---|---|---|---|
| `cnn2d`   (O(2), L=2)  | 13.81 ms | 400.51 ms | **19.86 ms** | **20.2×** | 29.0× → **1.4×** |
| `cnn2d_c8` (C8, L=2)   | 13.96 ms | 396.71 ms | **20.77 ms** | **19.1×** | 28.4× → **1.5×** |
| `cnn3d`   (SO(3), L=2) | 362.13 ms | 692.86 ms | **362.64 ms** | **1.9×** | 1.9× → **1.0×** |

Single `R2Conv` / `R3Conv` layers (`bench.py`), training iteration:

| config | fixed | learnable before | learnable after | speedup | basis rebuild before → after |
|---|---|---|---|---|---|
| `o2_profile`  | 0.82 ms | 36.11 ms | **1.77 ms** | 20.4× | 25.32 → **0.58 ms** |
| `so2_profile` | 0.81 ms | 64.26 ms | **1.78 ms** | 36.1× | 38.71 → **0.58 ms** |
| `o2_small`    | 0.76 ms | 21.53 ms | **1.72 ms** | 12.5× | 15.09 → **0.58 ms** |
| `so2_small`   | 0.77 ms | 34.85 ms | **1.79 ms** | 19.5× | 22.07 → **0.60 ms** |
| `d8_small`    | 0.77 ms | 28.39 ms | **1.66 ms** | 17.1× | 18.37 → **0.54 ms** |
| `so3_small`   | 0.81 ms | 58.62 ms | **1.81 ms** | 32.4× | 34.53 → **0.59 ms** |
| `so3_profile` | 0.82 ms | 58.49 ms | **1.79 ms** | 32.7× | 34.58 → **0.59 ms** |

The learnable path is no longer dominated by basis reconstruction: for `cnn3d` it now
costs the same as fixed equivariance, and for the 2D nets it is within 1.5×.

A wide single layer (O(2), L=4, **128 → 128** fields of 4 irreps, batch 32, 28×28),
via `python experiments/cnn_profile_claude.py --compare`:

| mode | ms/iter | vs original | fused map |
|---|---|---|---|
| `original` | 39.65 | reference | — |
| `coeff` (coeff-level only) | 25.78 | 1.5× | ~0 MiB |
| `fused` (both) | **3.04** | **13.0×** | 4.6 MiB |
| `fixed` (non-learnable) | 2.81 | 14.1× | — |

Two things worth noting. The learnable path is now within **1.08×** of fixed
equivariance on a large layer. And the fused map is **4.6 MiB — the same size as for
the 32 → 48 layer**: samplers are built per pair of *representations*, so `T` does not
grow with layer width, only with the representation size, the number of sampling
points and the bandlimit. Widening a network is therefore free as far as these maps
are concerned.

---

## 2. Diagnosis

Because the degree of equivariance is learnable, the steerable basis depends on
parameters and must be rebuilt after every update — `escnn2` therefore replaces
escnn's cached `BlocksBasisExpansion` with a `BlocksBasisSampler` that re-samples
every forward pass. The reconstruction was assembled from hundreds of tiny
per-irrep-pair tensors, which is pathological on a GPU.

Profile of **one training iteration** of the `o2_profile` layer
(`profile_hotpath.py`, so wall clock includes profiler overhead):

| metric | original | after |
|---|---|---|
| `cudaLaunchKernel` calls | **1168 / iter** | 64 / iter |
| op invocations producing CUDA work | **2743 / iter** | 140 / iter |
| self **CPU** time | **108.53 ms / iter** | 4.77 ms / iter |
| self CUDA time (leaf ops) | 5.78 ms / iter | 1.64 ms / iter |
| `aten::copy_` | 595 / iter | 10 / iter |
| wall clock (profiled) | 75.46 ms / iter | 3.49 ms / iter |

Two things stand out:

1. **It was CPU/launch-bound, not compute-bound.** 108 ms of CPU time against 5.8 ms
   of GPU kernel time. The work was ~2700 dispatches, 1168 kernel launches, 2682
   `as_strided` + 828 `permute` + 749 `view` calls per iteration.
2. **The arithmetic is negligible.** `count_calls.py` shows those thousands of ops
   produce **836 floating-point numbers** for `o2_profile` — 66 `coeff()` calls
   returning `(2,2)`, `(4,2,2)`, `(1,1,1)` matrices. The convolution itself was
   1.58 ms of the 36 ms iteration.

Confirming it was overhead and not work: `so3_small` (basis dim 6 348) and
`so3_profile` (basis dim 67 712) both cost ~58 ms — a 10× difference in real work,
identical run time.

### The structural observation the fix rests on

Write `λ̂` for the *normalised* Fourier coefficients of the learnt likelihood
(`IrrepsMapFourierBLact.fts_out`). Everything downstream of `λ̂` —

* the irrep-to-irrep maps `c^{jj'}` (endomorphism contraction, block-diagonal
  placement, change of basis),
* the Clebsch-Gordan contraction and the irrep-restriction coefficients,
* the contraction against the sampled steerable harmonics,
* basis normalisation and masking,

— is **linear and homogeneous in `λ̂`**, and every other tensor is fixed at
construction time. The sampling points are fixed too (the convolution's kernel grid).
So the whole reconstruction is one constant matrix times a small vector:

```
basis = T · λ̂                 T constant,  dim(λ̂) = 18 for O(2) L=4,  35 for SO(3) L=2
```

Verified numerically before building on it (`scratchpad/check_linear.py`, method now
covered by `test_fused_equivalence.py`): `coeff(v1 + 2.5·v2) − (coeff(v1) + 2.5·coeff(v2))`
is **exactly 0.0**, and `coeff(0) = 0`.

---

## 3. What changed

Both fusion levels **measure** their constant matrix by running the original code once
per basis vector `e_f` of `λ̂`. Nothing re-derives the index algebra, so the fused
result is identical to the original by construction (up to float32 summation order).

### a. Basis-level fusion — `escnn2/fused_basis.py` (new)

Collapses the entire per-layer reconstruction into a single GEMM.
`SingleBlockBasisSampler.forward` now refreshes `λ̂` and does `T @ λ̂`, replacing
`self.basis.sample(points)` and everything under it.

* Built lazily on first forward, cached, invalidated by `normalize()` and by a change
  of sampling grid.
* `T` costs `n_points · out_size · in_size · n_basis · F` floats. Capped by
  `DEFAULT_BUDGET_BYTES` (512 MiB); over budget it declines and the coeff-level
  fusion below carries the layer.
* Measured cost of the GEMM: **0.026 ms** for `o2_profile` (`micro.py`).

### b. Coeff-level fusion — `_CoeffFusionMixin` in `escnn2/kernels/wignereckart_solver.py`

The memory-cheap counterpart, mixed into `LearnableWignerEckartBasis` and
`LearnableRestrictedWignerEckartBasis`. It fuses the map `λ̂ → all coefficient
blocks` and keeps the (few) contractions against the harmonics. Its constant matrix is
roughly `n_points · multiplicity / dim(j)` — about 20× — smaller than `T`, which is
what makes the wide 3D layers viable.

Blocks are laid out **grouped by basis harmonic**, so `sample_harmonics` takes one
contiguous *view* per harmonic instead of concatenating separately-computed blocks.
That alone removes the per-block device-to-device copies (`aten::copy_` 595 → 10/iter).

The original per-pair implementations are preserved as `_coeff_reference` — they are
the definition of the computation and what the constant map is measured from.

On its own (basis-level disabled) this gives 400.51 → 294.34 ms on `cnn2d` and
692.86 → 379.99 ms on `cnn3d`.

### c. Two genuine inefficiencies in `FTSoftmaxNormalisation` — `escnn2/kernels/fouriernonliniearity.py`

These help the original path too, and are value-identical:

* **A hidden device→host sync every forward pass.** `max(logits_max, torch.max(logits_id))`
  used Python's builtin `max` on two 0-dim CUDA tensors, which evaluates `b > a` and
  converts to a Python bool — stalling the pipeline to compute a value the GPU already
  had. Now `torch.maximum`.
* `logits - torch.max(logits_max)` re-reduced an already 0-dim tensor (no-op), and
  `update_identity_val` shifted the whole logits grid only to keep one element. Now
  indexes first, then subtracts.
* `A` and `A_identity` are stacked into one matrix (`A_stacked`, a **non-persistent**
  buffer, so existing checkpoints still load) so the two inverse Fourier transforms
  become one contraction.
* The tensor-level core is split out as `normalise()`, so `IrrepsMapFourierBLact` can
  call it without building and validating a `GeometricTensor` — pure Python overhead
  on a path that runs once per layer per update. `forward()` delegates to the same
  implementation, so they cannot drift.

Combined: 0.411 → **0.311 ms** per layer per iteration. This is now the largest
remaining learnable-specific cost, and it scales with network depth (one irrepmap per
layer unless `--one_eq`).

### d. A latent silent-wrong-gradient guard — `escnn2/kernels/irreps_mapping.py`

`get_fourier_transforms` caches `fts_out` and clears the dirty flag together. If it
was last computed inside `torch.no_grad()` (an eval pass, a normalisation probe), a
later training forward would reuse a **detached** `fts_out` and never propagate a
gradient to `fts_in` — silently training nothing. Normal training never hit this
(the backward hook re-dirties every iteration), but the fusion probes run under
`no_grad`, so the hazard became reachable. Now the cache is also invalidated when the
cached value is detached while gradients are enabled, and both builders re-dirty the
maps when they finish probing.

---

## 4. Correctness

No pytest in the venv, so these are plain scripts returning exit codes.

```bash
cd benchmarks
python test_fused_equivalence.py     # each fusion level vs the ORIGINAL implementation
python test_numerics.py              # current code vs stored pre-optimisation goldens
python test_numerics.py --save --reference   # regenerate goldens from the original path
```

**`test_fused_equivalence.py`** is the decisive test. For the same model, parameters
and input it runs the reconstruction in all three modes (`original`, `coeff-fused`,
`basis-fused`) and compares the sampled basis, expanded filter, conv output, and
gradients w.r.t. **both** the expansion weights and `fts_in`. Gradients matter as much
as forward values here: it is entirely possible to keep the forward identical and
break the backward.

```
--- o2_profile ---
  [PASS] coeff-fused  vs original: worst rel err 1.07e-06 (grad::weights)
  [PASS] basis-fused  vs original: worst rel err 1.27e-06 (grad::weights)
```

All six configs pass at ≤ 1.3e-6 (float32 roundoff), 2D and 3D, continuous and
discrete groups.

**`test_numerics.py`** pins the current code against goldens captured from the
original implementation (filter, output, loss, all gradients, `c^{jj'}` matrices,
`fts_out`, `z`), and additionally checks a **goldens-independent invariant**: with a
*uniform* likelihood the relaxed kernel constraint collapses to the ordinary steerable
one, so the layer must satisfy

```
op_h(κ) == ψ_out(h)ᵀ κ ψ_in(h)
```

exactly. Using 90° rotations and reflections, which permute a `k^d` grid exactly, this
is interpolation-free and lands at **~1e-7** for every config. It catches a broken
`c^{jj'}` construction even for irrep pairs that barely move the golden tensors. The
(spatial op, group element) pairing is discovered from a vanilla escnn conv used as an
oracle, so it generalises to 3D without hand-deriving axis conventions.

### Two traps worth knowing

* **TF32.** `test_fused_equivalence.py` disables it deliberately. With TF32
  convolutions (PyTorch's cuDNN default) a 1e-7 difference in the filter gets
  quantised to TF32's ~1e-3 mantissa granularity; individual taps land on different
  sides of a rounding boundary and, summed over ~1700 taps, show up as ~1e-5 in the
  conv output *even though the filters agree to 1e-7*. That is TF32, not the fusion —
  it cost an hour to pin down, so don't re-diagnose it.
* **Comparison criterion.** `test_numerics.py` compares max|Δ| relative to the
  tensor's own scale, not elementwise `torch.allclose`. The fused path reassociates
  float32 sums, so near-zero entries can exceed `rtol*|entry|` while the tensor is
  accurate to ~1e-6; an elementwise test reports that as a regression.

---

## 5. Tooling left behind

| file | purpose |
|---|---|
| `common.py` | configs (2D/3D, continuous/discrete), deterministic parameter init with a *non-uniform* likelihood, input builders |
| `bench.py` | timing per layer, `--parts` for a stage breakdown, `-o` for JSON |
| `bench_network.py` | end-to-end on the real `SteerableCNN`/`SteerableCNN3D`, all three modes, reports fused-map memory and build time |
| `profile_hotpath.py` | op-level profile, launch counts, CPU-vs-GPU boundedness |
| `count_calls.py` | how many times each stage runs per forward, and how few numbers it produces |
| `micro.py` | breakdown of what remains (normalisation vs GEMM vs weights contraction) |
| `test_fused_equivalence.py`, `test_numerics.py`, `goldens.pt` | correctness |
| `../experiments/cnn_profile_claude.py` | flagged variant of `cnn_profile.py`: `-m {fused,coeff,original,fixed}`, `--compare`, `--no-trace`, and the layer geometry as CLI arguments |
| `baseline.json`, `fused_v1.json`, `fused_v2.json` | raw measurements |

Two switches for A/B measurement, both default `True`:

```python
escnn2.basissampler_singleblock.FUSE_LEARNABLE_BASIS   # basis-level (one GEMM)
escnn2.kernels.wignereckart_solver.FUSE_COEFF          # coeff-level
```

### Measurement pitfalls found the hard way

* **Time a full training step.** `λ̂` is cached until the `fts_in` backward hook
  fires, so a forward-only loop measures a cache hit, not the work.
* **Never call `model.modules()` / `model.parameters()` inside a timed region.** The
  module tree of one of these layers is large enough that a walk costs ~7 ms —
  more than the training step being measured. This produced a bogus "8.5 ms basis
  expand" reading inside a 1.88 ms iteration until it was traced to the benchmark
  helper. (The experiment scripts get this right: `get_irrepsmaps()` is called once
  outside the training loop.)
* **Unique `layer_id`s per model built in one process.** `IrrepsMapFourierBLact._cached_instances`
  is keyed on `(layer_id, group, L)` and the cached instance keeps whatever device it
  was last moved to, so reusing an id after a `.cuda()` hands a CUDA irrepmap to a
  freshly-built CPU layer — it fails with a confusing device-mismatch error deep in
  `sample_harmonics`. `build_model(..., layer_id_offset=N)` and the `iteration`
  argument of `SteerableCNN` exist for this.
* Absolute ms drift between invocations (GPU clocks); compare modes measured in the
  same process, which is what `bench_network.py` does.

---

## 6. Where to continue

Ordered by expected value.

1. **The softmax normalisation, ~0.31 ms per layer per iteration** — now the largest
   learnable-specific cost, and multiplied by depth. It is ~14 tiny ops on an
   18-element vector, so it is pure dispatch overhead. A `torch.compile` on
   `FTSoftmaxNormalisation.normalise` (single static shape, called once per layer)
   or a hand-written custom autograd `Function` should mostly remove it. Note
   commit `11b1e9e` reverted an earlier `torch.compile` attempt on the *harmonics
   contraction* — a much worse target (many shapes, hence
   `torch._dynamo.config.cache_size_limit = 200`). This one is well-conditioned;
   put it behind a flag and measure.
2. **Backward through the expand path, ~0.95 ms vs 0.58 ms forward** — larger than the
   forward and now the bigger half. Likely autograd engine overhead over many small
   nodes. Folding normalisation + GEMM into one custom `Function` would cut node
   count in both directions.
3. **Share `T` across layers with identical structure.** `T` depends only on the
   basis structure (reprs, points, `L`), *not* on the irrepmap's values, so layers
   with different `layer_id` but the same shape could share one matrix. For a deep
   net that cuts both the 108 MiB (`cnn2d`) of fused maps and most of the 6–36 s
   build time. Needs a careful cache key.
4. **Build time.** `T` costs `F` forward passes of the original path per layer
   (first step 0.4–0.9 s; model construction 6 s for `cnn2d`, 36 s for `cnn3d`,
   though most of that is escnn's own basis construction, which the fixed path pays
   too). Could be cut by batching the probe over `f` instead of looping.
5. **Raise or tune `DEFAULT_BUDGET_BYTES`.** With 95 GB available, 4 of `cnn3d`'s 6
   samplers currently decline the basis-level map at the 512 MiB default. Worth
   re-tuning, though the gain is small because `cnn3d` is convolution-bound.
6. **`cnn3d` is now convolution-bound** (362 ms, same as fixed equivariance). Further
   basis work will not help it; that would be a kernel/batching question instead.

### Not done / caveats

* `so3_profile`'s basis-level `T` is 308.9 MiB for a single layer. The budget check
  handles it, but a genuinely large 3D model will run mostly on coeff-level fusion.
* Only `learnable_eq=True` through `R2Conv`/`R3Conv` was benchmarked. `Linear`
  (0-dim base space) and `ImplicitConv` share `SingleBlockBasisSampler` and should
  benefit, but were not measured.
* AMP was not exercised. The fused contraction deliberately runs in float32 outside
  autocast; worth checking against a real AMP training run.
* The deprecated classes in `wignereckart_solver.py` (`*OLD`, `*OLDOLD`) and
  `wignereckart_solver_old.py` were left untouched.
