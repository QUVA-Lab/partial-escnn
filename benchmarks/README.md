# GPU efficiency of the learnable degree of equivariance

Working log for the optimisation of the learnable-equivariance path (the
`learnable_eq=True` route through `escnn2/`). It records the diagnosis, what was
changed, the measured effect, how correctness was verified, and where to pick the
work up next.

All numbers below were measured on one **NVIDIA H100 (95 GB)**, PyTorch 2.5.1+cu124,
using the venv at `/home/larsve/projects/thesis_venv`.

## Recommendations for learnt equivariance (summary, 2026-10-23)

What the experiments in sections 11–20 support; evidence in brackets.

**Default recipe (3D point clouds):** `-g O3 --learn_eq -L 2 -L_out 4 --likelihood square
--eq_warmup <10–20% of the epochs> -kl 1 -kl_U 1 --nest 10 --pd -align 0`, gated non-linearities and
head batch norm (both defaults). `--pd -align 0` costs no accuracy (five seeds, ModelNet10 aligned and
-z: −0.04 to +0.15 points, paired p 0.28–0.81; §18). The full recipe (three seeds) matches the
baseline's accuracy (within 0.3 points), keeps the layers nested and brings λ closer to the network
(mean |e − f| 0.23 → 0.18 aligned, 0.26 → 0.20 on ModelNet10-z; the z preference is kept, §17).

| decision | recommendation | why |
|---|---|---|
| non-linearity | gated | sampled FourierELU leaks; a "fixed" O(3) net learns orientations (§10) |
| band limits | `-L 2 -L_out 4` (L_out ≥ 2 L) | at L_out 2 the used λ is not a density; L 4 runs away (§12) |
| normalisation | `square`, with the recipe | with the recipe it matches or beats grid on ModelNet10, ModelNet10-z and chiral (0.95, where square alone overfits at 0.71 and the grid recipe is unstable), best calibration, λ exactly what the layers use (§20); without the recipe use grid; not quadrature / smoothed / sos (§13) |
| warm-up | 10–20% of the epochs | removes most unneeded breaking (§12) |
| KL | `-kl 1 -kl_U 1`, also with `--nest` | stronger KL pulls λ to uniform at no gain (§14); without the inter-layer KL the last layer runs away (eq < 0 on aligned ModelNet10, §17) |
| nesting | `--nest 10` | removes regains at no cost, calibration a little better (§17) |
| mode / alignment | `--pd -align 0` | fixes the mode exactly at no accuracy cost; the alignment loss itself makes λ break symmetry on rotation-augmented data (§18) |
| known global symmetry | `--eq_subgroup NAME`, fixed axis | free, λ gets the task's shape (§16) |
| symmetry only local (e.g. per digit) | `--eq_subgroup NAME --eq_subgroup_layers 2` (early layers only), or none | all layers: c4 on Double MNIST 0.91 → 0.47; first 2 of 6: free (§19, §20) |
| subgroup axis unknown | `--eq_axis shared --eq_axis_init data` | from the data's principal axis it ends 0.4–1.5° from the true axis and equals a fixed axis; from a random start it does not move (§16, §20). Needs data that single out an axis |
| λ must match the network quantitatively | `--calib 10` | r(e, f) 0.88–1.00, but 4× training time (§16) |
| avoid | `--eq_wd`, `--class_fn`, `--head_norm none/spectral` | no gain over warm-up; head gain control costs 7–24 points (§12, §16) |
| precision | bf16 | reproduces fp32's λ; fp16 differs through GradScaler (§8) |
| 2D scripts | basis normalised (default since the `--no_norm` fix); `--nest`, `--pd`, `--eq_subgroup[_layers]` available | normalised basis +1–2 points on MedMNIST (§20) |
| comparisons with fixed | 16 channels | at 4 the fixed baseline is weak (§12) |

**Reading λ.** Use eq(h) = 1 − TV(λ, λ(h⁻¹·)) of the likelihood the layers use (λ_layer for runs
before the Fourier fix), not the distance from uniform. Magnitudes are relative to the network's
gain: compare layers or datasets with the same architecture, or use the yardstick
(`analysis/full_runs/calibration.py`). The shape (which elements break most) is more reliable than
the size, and the layer profile barely depends on the data's augmentation. Check new runs with
`analysis/full_runs/nesting.py` and `pd_check.py`, and new architectures with a functional
invariance check on the GPU.

---

## 0. Fixed: `SteerableCNN3D` ignored `learn_eq=False`

`networks/networks_cnn.py`, `SteerableCNN3D.__init__`, had (since the initial commit)

```python
self.learn_eq = (learn_eq,)                 # a 1-tuple -- always truthy
self.normalise_basis = (normalise_basis,)   # same
```

passed straight to `R3Conv(learnable_eq=..., normalise_basis=...)`. So **every
`SteerableCNN3D` built learnable-equivariance layers, and `--no_norm` was ignored for
it**, until the fix (both trailing commas removed). `SteerableCNN3DResnet` and the 2D
networks were not affected. 3D runs of `medical_mnist2d.py` / `eval_model.py` without
`--resnet` and without `--learn_eq` made before the fix actually learnt a degree of
equivariance from a uniform start; any such "fixed equivariance" result should be
re-run.

For this log: the earlier conclusion "`cnn3d` learnable = fixed, convolution-bound"
compared learnable against learnable. All 3D "fixed" numbers below are genuinely
fixed (they were measured with an equivalent benchmark-side workaround before the fix).

## 0b. Fixed: the layers did not use the normalised likelihood

Until 2026-10-21 the Wigner-Eckart solver got the likelihood's Fourier coefficients in escnn's
convention, which differs from the one the λ-averaged kernel needs: the layers used
λ_layer(g) = Σ_ψ √d_ψ [ψ-part of λ](g⁻¹) (SO(2): √2 λ(g)) instead of the λ that is normalised,
regularised and analysed. λ_layer is about twice as peaked and not non-negative. Details,
impact on the earlier results and the fix: section 15.

## 1. Headline result

A full training iteration (forward + backward + optimizer step) of the project's own
`SteerableCNN` / `SteerableCNN3D` (`bench_network.py`, default batch: 8 for 2D, 2 for 3D):

| network | fixed equivariance | learnable, original | learnable, round 1 | learnable, **now** | overhead vs fixed |
|---|---|---|---|---|---|
| `cnn2d`   (O(2), L=2)  | 14.2 ms | 400.5 ms | 21.0 ms | **16.5 ms** | 29× → **1.16×** |
| `cnn2d_c8` (C8, L=2)   | 13.9 ms | 396.7 ms | 20.8 ms | **16.7 ms** | 28× → **1.20×** |
| `cnn3d`   (SO(3), L=2) | **20.4 ms** | 692.9 ms | 367 ms | **31.0 ms** | 34× → **1.5×** |

("Round 1" is the state after the basis/coeff-level fusion of section 3a-d; "now"
adds 3e-3i. The 3D fixed number is the corrected one, see section 0 -- it was
previously reported as 362 ms.)

**Larger batches.** The learnable overhead is a per-step constant (it depends on the
layers, not on the data), so it vanishes as the batch grows:

| network | batch | fixed | learnable | ratio |
|---|---|---|---|---|
| `cnn2d`    |  256 | 21.2 ms | 22.5 ms | 1.06× |
| `cnn2d`    | 1024 | 56.0 ms | 57.2 ms | 1.02× |
| `cnn2d`    | 4096 | 202.5 ms | 203.5 ms | 1.005× |
| `cnn2d_c8` |  256 | 17.7 ms | 18.5 ms | 1.05× |
| `cnn2d_c8` | 4096 | 144.7 ms | 145.8 ms | 1.01× |
| `cnn3d`    |   16 | 68.3 ms | 78.9 ms | 1.16× |
| `cnn3d`    |   64 | 249.3 ms | 260.6 ms | 1.05× |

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

(Single-layer numbers are from round 1.)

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

### e. Cross-layer batched normalisation — `_BatchedFTSoftmaxFn` in `fouriernonliniearity.py`

After round 1 the softmax normalisation was the largest learnable-specific cost: ~40
tiny autograd ops forward+backward per likelihood (one per layer), ~1 ms of CPU per
layer per step for ~1 µs of GPU arithmetic, i.e. pure dispatch and autograd-node
overhead. Two changes:

* **One autograd node with a hand-derived backward** (`_BatchedFTSoftmaxFn`). The
  derivation is in its docstring; the subtle part is `identity_val = L[e] − max(m, m_id)`,
  whose gradient must split over tied maxima exactly as autograd splits `torch.max`
  (evenly) and `torch.maximum` (halves) — ties are the *normal* case at a uniform
  initialisation. `_normalise_reference` keeps the plain-autograd definition.
* **All stale likelihoods of a model are normalised in one call.** When an irrepmap
  needs a refresh, `IrrepsMapFourierBLact._refresh_fts` also refreshes every other
  stale irrepmap with the same grid layout (`FTSoftmaxNormalisation.batch_key`), stacking
  their (per-instance, randomly drawn) identity grids. Layers that run later then hit
  their cache, exactly as after refreshing themselves.
  The Function returns **separate outputs per row**, so a row whose outputs are unused
  receives `None` and its parameter no gradient. With a stacked input it would receive
  zeros, which sets `.grad`, fires the dirty hook (so a stale irrepmap from a previous
  model in the same process would be re-normalised forever) and moves Adam.

`cnn2d`: 21.0 → **16.7 ms**. Switch: `escnn2.kernels.fouriernonliniearity.FUSE_NORMALISATION`.

While there: `_stacked_A` cached `A_stacked` keyed only on device/dtype, so a
`load_state_dict` (which copies a checkpoint's random `A_identity` in place) left it
stale. Both stacking caches are now keyed on tensor identity *and* `_version`
(`matrices_version()`).

### f. Out-of-place basis assembly — `_sample_kernel_basis` in `basissampler_singleblock.py`

escnn's `SteerableKernelBasis.sample` assembles a direct-sum basis by letting every
irrep-pair sub-basis write **in place into a slice** of one preallocated tensor per
harmonic. Fine for escnn, which samples once at construction; here it runs with
autograd every step, and the backward of each in-place write into a view
(`CopySlices`) clones the *entire* tensor — cost ∝ (#irrep pairs) × (basis size). On
the 3D net that was ~95% of a training step: half of the GPU time was device-to-device
memcpy, a third `add_`, the rest `fill_`.

Each pair owns a contiguous range of basis rows and its own `(o, i)` sub-block, so the
same tensor is obtained by sampling each pair into a fresh tensor, zero-padding it and
concatenating once: O(size) both ways. The two live `sample_harmonics` likewise
return their result directly when no `out` buffer is passed (`_sample_harmonics_new`),
as a single GEMM instead of an `einsum` (whose CPU-side planning cost ~5× the matmul
at these sizes). Also:

* **Repeated irrep pairs are sampled once.** A field type repeats irreps and
  repeated pairs share one sub-basis object (escnn2 caches them per irrep pair and
  `layer_id`), so half the sampling was recomputing identical results.
* **Harmonics cached** per sampling grid (they depend only on the points).

`cnn3d`: 367 → 95 ms. Switch: `escnn2.basissampler_singleblock.OUT_OF_PLACE_ASSEMBLY`.

### g. A device→host sync per sampler — `SingleBlockBasisSampler._mask_and_normalise`

`basis[mask]` with a boolean mask computes `nonzero()` on the host: a sync on every
forward and backward of every sampler on the coeff-level path. Now a precomputed
integer index (`index_select`), skipped entirely when the mask keeps everything.
95 → 86 ms on `cnn3d`.

### h. Direct-sum-level fusion — `escnn2/fused_directsum.py` (new)

The memory-cheap middle level between coeff-level and basis-level fusion, used when the
basis-level map is over budget (4 of `cnn3d`'s 6 samplers). It re-expresses the whole
direct sum as

```
c   = W @ fts_out                          one GEMV: every coefficient block of every pair
P_j = Ys_j @ c[rows_j].T                   one GEMM per harmonic j
S_j = zeros.index_copy(dst_j, P_j[:, src_j])   blocks into the (b, o, i) layout
```

`W` is literally the irrep pairs' own measured coeff maps, concatenated with rows
grouped by harmonic (no padding — the same few MiB the pairs already hold), and
`src_j`/`dst_j` encode the layout escnn's `_slices` and `sample_harmonics` define.
At build time it is compared, in true fp32 and with a *random* coefficient vector,
against the out-of-place reference assembly and declines with a warning on mismatch
(the check caught a TF32 artefact during development: under
`set_float32_matmul_precision("high")` two equivalent contractions differ by ~3e-4).

One trap fixed on the way: gathering from a padded zero column instead of
`index_copy` makes the backward an `index_add` in which every empty position hits that
one column — atomics contending on a single address, ~3 ms per layer.

`cnn3d`: 80 → **31 ms**, using 100 MiB of maps for the four layers (vs ~18 GiB if they
had basis-level maps instead, which gives ~55 ms). With basis-level fusion disabled
entirely, direct-sum alone gives 31.2 ms on `cnn3d` and 20.7 ms on `cnn2d` (vs 16.5 ms
with basis-level maps) at near-zero memory — a good fallback for large models.
Switch: `escnn2.basissampler_singleblock.FUSE_DIRECT_SUM`.

Fusion levels now, in order of preference per sampler: basis-level map (if within
`DEFAULT_BUDGET_BYTES`) → direct-sum → coeff-level → original.

### i. Precision guards under autocast

See section 7. The batched normalisation, the coeff-level GEMM, the direct-sum fusion
and `kl_divergence` now run in fp32 even inside `torch.autocast` (the basis-level GEMM
already did).

### j. Fused maps were measured in half precision under autocast

All fused maps are built lazily on the first forward pass. In a training script that
runs its forward inside `torch.autocast` (as `medical_mnist2d.py` always has), the
probes that *measure* the maps ran the reference code with fp16/bf16 matmuls, so:

* the basis-level `T` and the coeff-level maps were silently built with ~1e-3 rounding
  baked in, used for the rest of training;
* the direct-sum self-check (3h) correctly rejected its map, so those layers fell back
  to the unfused path: AMP training steps were **1.85× slower than fp32** (111 vs 60 ms).

Now `SingleBlockBasisSampler.forward` runs entirely outside autocast (the basis it
returns is fp32 on every path, as the basis-level GEMM's already was; the convolution
still runs in half precision), and the three builders disable autocast themselves.
`test_amp.py` gained a check that maps first built under fp16 autocast equal maps built
in fp32 (they do, to ≤3e-8) and that no sampler falls back.

### k. `get_distribution`: ~280 s → ~2.4 s per 3D run

`IrrepsMapFourierBLact.get_distribution` (used by `log_learned_equivariance` in the
experiment scripts to plot the learnt likelihoods) samples the likelihood on SO(3)/O(3)
grids through `InvFourier`, whose sampling matrix has rows `rho(g) @ kernel` for every
grid element -- 40,301 for the sphere grid at the scripts' `n=100`. Five problems:

1. **escnn evaluates the representation one element at a time** in Python (Wigner-D via
   lie_learn plus a scipy block-diagonal per element, ~1 ms each): 46.5 s of a 47.8 s
   first call. `fouriernonliniearity.sampling_matrix_so3` builds the whole matrix in one
   batched step: for each irrep, `psi(exp(v)) = expm(Σ_k v_k J_k)` with the generators
   `J_k` taken from escnn's own `psi` by a matrix logarithm (exact), one batched
   `torch.linalg.matrix_exp` over all elements, and `psi((f, v)) = psi((f, 0)) psi((0, v))`
   for O(3). It is validated against escnn's element-by-element result on a sample of the
   grid and falls back to the slow path (with a warning) on disagreement. The two agree
   to ~1e-12 for the same rotation vectors; on the grids, to ≤6e-7 (float32 storage).
2. **The rotation vectors were recovered by `element.to("EV")`** (2.2 s, and
   ill-conditioned for rotations by ~π, which the grids contain). `_grids_3d` now records
   them while creating the elements -- created exactly as before, since the plotting code
   uses them.
3. **One sampler per layer**, although all layers share group, bandlimit and grid; and
   the 40k grid elements were rebuilt for every layer even when discarded. Now shared
   (`_INV_FOURIER_CACHE`), and grids are only built on a cache miss.
4. **The sphere sampler was built even for `sphere=False`** (the per-epoch calls); now
   only when asked for. This also fixes `sphere=True` returning no sphere data when the
   per-axis sampler had already been cached.
5. **The samplers were registered submodules**, so their sampling matrices (27 MB for
   SO(3), `L_out=4`, `n=100`; one copy per layer before sharing) went into every
   `state_dict` and checkpoint once a distribution had been plotted (169 MB vs 36 MB
   checkpoints for the section 8 model), and strict `load_state_dict` failed depending on
   whether the saving/loading model had plotted yet. They are now plain attributes outside
   the module tree. (The loaders in `eval_model.py` / `plot_r3_eq_error.py` use
   `strict=False`, so old checkpoints with those keys still load.) Also: the per-layer
   cache ignored `n_theta`; it is now part of the key.

Per 3D run (6 SO(3) layers): ~280 s originally → 0.6 s for the per-axis plots plus 1.8 s
the first time the sphere is plotted. A cached call is ~2.5 ms. Test:
`test_get_distribution.py` (SO(3) and O(3) vs escnn's construction on the same grids,
validation rejects a wrong matrix, nothing in `state_dict`, timing).

---

## 4. Correctness

Plain scripts returning exit codes, with verbose output. The same checks run under pytest in `tests/` (one
module per script; `pytest -n 12` from the repo root, see CLAUDE.md).

```bash
cd benchmarks
python test_fused_equivalence.py     # each fusion level vs the ORIGINAL implementation
python test_numerics.py              # current code vs stored pre-optimisation goldens
python test_numerics.py --save --reference   # regenerate goldens from the original path
python test_normalisation.py         # fused/batched normalisation vs plain autograd
python test_network_equivalence.py   # whole networks, real loss, several optimizer steps
python test_amp.py                   # likelihood path stays fp32 under bf16/fp16 autocast
python test_get_distribution.py      # batched likelihood sampling for plots vs escnn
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
discrete groups. It now runs five modes: `original` (escnn's in-place assembly, no
fusion), `out-of-place`, `coeff-fused`, `direct-sum` and `basis-fused`.

**`test_normalisation.py`** compares `_BatchedFTSoftmaxFn` with `_normalise_reference`
for O(2), SO(2) and SO(3), with and without identity grid, a smaller output bandlimit,
the tied uniform case, and the batched multi-likelihood path (including that an
unused row gets *no* gradient): 228 comparisons, worst 8.9e-7.

**`test_network_equivalence.py`** is the one that sees interactions between layers.
It trains `cnn2d`, `cnn2d_c8` and `cnn3d` for a few SGD steps with the loss the
experiment scripts use — task + KL (layer-to-layer and vs uniform) + alignment — so
the gradients through `fts_out`, `z` and `identity_val` of every layer are exercised,
as is the refresh protocol across steps. `--only {basis,coeff,norm,assembly,directsum}`
switches off a single level. Two things were needed to make it meaningful:

* **Lock-step, not free-running.** At each step both modes compute gradients from the
  same parameters, then the step is taken with the fused ones. Comparing free-running
  trajectories is useless for `cnn3d`: even the same mode run twice diverges to O(1)
  within three steps (`--noise-floor`).
* **A conditioning control.** These nets amplify roundoff ~1000× in backward:
  nudging the *reference's own* `fts_in` by one part in 1e7 moves its gradients by
  5e-5 – 1.4e-4 at initialisation -- and by 3e-3 – 1e-2 for `cnn3d` after a single
  optimizer step. The test measures this at every step, from that step's parameters,
  and passes when the fused-vs-reference error is within 5× of it. (Measuring it only
  at step 0 made the `cnn3d` comparison flaky at step 1, at the previous commit too.) Forward quantities agree to ~1e-7 throughout (`fts_out`,
  `z`, every layer's filter; logits 8e-7). With only the normalisation switched,
  the 2D nets agree to 1.7e-7.

**`test_amp.py`** (see section 7) checks under bf16 and fp16 autocast that `fts_out`,
`z`, `identity_val`, the KL terms, the fused-map outputs and `fts_in.grad` are fp32,
that the likelihood-path quantities match a pure-fp32 run (they do, to ≤3e-7), and
that the likelihood still trains in a 20-step bf16 run.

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
| `bench_network.py` | end-to-end on the real `SteerableCNN`/`SteerableCNN3D`; `--modes {original,coeff-fused,direct-sum,both-fused}`, `--batch N`; reports fused-map memory (basis-level and direct-sum) and build time |
| `profile_network.py` | op-level profile of a full network training step (`--net`, `--fixed`, `--trace`) |
| `profile_hotpath.py` | op-level profile, launch counts, CPU-vs-GPU boundedness |
| `count_calls.py` | how many times each stage runs per forward, and how few numbers it produces |
| `micro.py` | breakdown of what remains (normalisation vs GEMM vs weights contraction) |
| `test_fused_equivalence.py`, `test_numerics.py`, `goldens.pt` | correctness, per layer |
| `test_normalisation.py` | fused / batched normalisation vs plain autograd |
| `test_network_equivalence.py` | whole-network lock-step training equivalence with a conditioning control (`--only`, `--noise-floor`, `--warmup`, `--batch`) |
| `test_amp.py` | fp32-ness and precision of the likelihood path under bf16/fp16 autocast, AMP training smoke test |
| `test_get_distribution.py` | `get_distribution`'s batched SO(3)/O(3) sampling matrices vs escnn's element-by-element construction |
| `bench_amp_scaling.py` | fp32 / fp16 / bf16 training-step time and memory vs network width and batch (3D) |
| `../experiments/cnn_profile_claude.py` | flagged variant of `cnn_profile.py`: `-m {fused,coeff,original,fixed}`, `--compare`, `--no-trace`, and the layer geometry as CLI arguments |
| `baseline.json`, `fused_v1.json`, `fused_v2.json` | raw measurements |

Switches for A/B measurement, all default `True`:

```python
escnn2.basissampler_singleblock.FUSE_LEARNABLE_BASIS   # basis-level (one GEMM)
escnn2.basissampler_singleblock.FUSE_DIRECT_SUM        # direct-sum level (needs FUSE_COEFF)
escnn2.basissampler_singleblock.OUT_OF_PLACE_ASSEMBLY  # out-of-place basis assembly
escnn2.kernels.wignereckart_solver.FUSE_COEFF          # coeff-level
escnn2.kernels.fouriernonliniearity.FUSE_NORMALISATION # batched single-node normalisation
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
* **One `.backward()` per step.** A micro-benchmark that calls `.backward()` once per
  tiny sub-computation measures the fixed cost of entering the autograd engine, not
  the sub-computation; this once made the normalisation look like 1.2 ms/layer.
* **Check that "fixed" is fixed** (section 0 -- it wasn't, for the 3D net).
* **TF32 in self-checks.** Anything that validates one contraction against an
  equivalent one must disable TF32 first (see 3h).

---

## 6. Where to continue

Items 1-2 of the previous list (normalisation, backward node count) are done (3e). The
3D net is no longer convolution-bound as previously claimed -- that was section 0.
Ordered by expected value:

1. **The remaining 3D gap (31 vs 20 ms at batch 2).** Profile with
   `profile_network.py --net cnn3d`. Part is the four direct-sum layers (one GEMV,
   ~6 GEMMs + gathers each, forward and backward), part the two basis-level GEMVs
   over 142 MiB of `T` (memory-bound: `T` is read in forward and again in backward).
   It is a per-step constant of ~10 ms: 1.16× at batch 16, 1.05× at batch 64.
2. **Wide layers: the weights×basis contraction** (section 9). For wide nets the
   learnable overhead is dominated by that contraction's forward and basis-gradient,
   in full-fp32 GEMMs. Options: run it in TF32 (it is part of the conv weight, not of
   the likelihood path -- the conv itself already uses TF32), or under autocast let it
   follow the trunk's precision (it already does: it sits outside the sampler); or
   restructure the basis gradient as a contraction with `T` directly.
3. **Fixed-cost syncs in escnn itself**, paid by fixed and learnable alike:
   `FieldDropout` syncs even at `p=0` (`escnn/nn/modules/dropout/field.py:152,155`) and
   `IIDBatchNorm3d` calls `torch.allclose` inside an `assert` every training step
   (`batchnormalization/iid.py:265,270`): ~30 device→host syncs per `cnn3d` step. Not
   patched because they live in the installed escnn; skipping a `p=0` dropout in the
   network definitions, or running with `python -O` (which strips the asserts), would
   remove most of them.
4. **Basis-level vs direct-sum choice by cost, not only by budget.** Direct-sum is
   within 1.25× of basis-level on 2D and equal on 3D at a fraction of the memory;
   `T` for one `so3_profile` layer is 309 MiB. A smaller `DEFAULT_BUDGET_BYTES`
   (e.g. 64 MiB) would cost little time and save a lot of memory on large models.
5. **Share `T` / `W` across layers with identical structure.** Both depend only on the
   basis structure (reprs, points, `L`), not on the irrepmap's values. Needs a careful
   cache key.
6. **Build time.** Model construction is 6 s (`cnn2d`) / 36 s (`cnn3d`), mostly escnn's
   own basis construction for the learnable path (fixed builds in 1-2 s). On top, the
   first training step builds the fused maps: 41 s in the 3D experiment of section 8
   (`-L_out 4`), ~18% of a 25-epoch run, mostly the coeff-level probes (~72k reference
   `coeff` calls: one probe per Fourier coefficient per irrep-pair block). Batching the
   probe over the coefficients would cut that by ~`F`×.

### Not done / caveats

* `so3_profile`'s basis-level `T` is 308.9 MiB for a single layer. The budget check
  handles it, but a genuinely large 3D model will run mostly on coeff-level fusion.
* Only `learnable_eq=True` through `R2Conv`/`R3Conv` was benchmarked. `Linear`
  (0-dim base space) and `ImplicitConv` share `SingleBlockBasisSampler` and should
  benefit, but were not measured.
* AMP: covered by `test_amp.py` (section 7), but not yet by a full AMP training run
  of an experiment script.
* Known, debug-switch-only: with `FUSE_LEARNABLE_BASIS=True` but `FUSE_COEFF=False`
  (not a default combination), `cnn3d`'s `fts_in` gradients are wrong on the *first*
  step only — an interaction between the lazy basis-level build and the reference
  coeff path; steps after that agree. Pre-existing, reproduced with every round-2
  change switched off. The default (both on) agrees with the original from step 0.
* The deprecated classes in `wignereckart_solver.py` (`*OLD`, `*OLDOLD`) and
  `wignereckart_solver_old.py` were left untouched.

---

## 7. Precision and AMP

**Recommendation: keep `fts_in` and the whole likelihood path in fp32, also under
AMP** -- `fts_in → logits → softmax → z / identity_val → fts_out → basis`. The conv
weights and activations can use bf16/fp16 under standard AMP as in any CNN.

Why this path is special:

* **Conditioning.** Nudging `fts_in` by one part in 1e7 moves the gradients by 5e-5 –
  1.4e-4 (`test_network_equivalence.py`'s control), i.e. ~1000× amplification. bf16
  stores values to ~4e-3 relative, fp16 to ~5e-4 -- four to five orders coarser than
  fp32. (A crude extrapolation, since the response is not linear that far out, but it
  says the gradients are very sensitive to how precisely these few numbers are held.)
* **`identity_val` is a cancellation**, `L[e] − max(L)`, which the alignment loss drives
  to zero. A difference of two nearly equal half-precision numbers is mostly rounding
  error, so the alignment loss would push on noise.
* **`z` and the KL terms** go through `exp(L − m)`, its mean and its log; small logit
  errors shift the partition function directly.
* **Small updates get lost.** 10-35 parameters per layer; an update below bf16's
  spacing at that value rounds to nothing and the likelihood stops training. Standard
  AMP keeps fp32 master weights; pure-bf16 parameter storage would not.
* **It is free.** A few dozen floats and a handful of tiny ops per layer.

**What matters under autocast is the computation, not only the storage.** Even with
fp32 `fts_in`, autocast runs `mm`/`bmm`/`einsum`/1-D `@` in half precision. Now guarded
with `torch.autocast(..., enabled=False)` (in both forward and backward where it is a
custom Function): the basis-level GEMM (already), `_BatchedFTSoftmaxFn` and the
reference normalisation, the coeff-level GEMM (`_CoeffFusionMixin._coeff_flat`), the
direct-sum fusion, and `IrrepsMapFourierBLact.kl_divergence` -- the last one found by
`test_amp.py`: unguarded, the KL terms were off by 4e-3 – 9e-3 (bf16) and the
likelihood's auxiliary-loss gradient by up to 3e-3.

**`test_amp.py` results** (all nets, both normalisation implementations): under bf16 and
fp16 autocast `fts_out`, `z`, `identity_val`, the KL terms and the fused-map outputs are
fp32 and match a pure-fp32 run to ≤3e-7; `fts_in.grad` is fp32 and finite; the filters
themselves are bf16/fp16 (the conv trunk is, as intended, in half precision). A 20-step
bf16 Adam run trains the likelihood (`fts_in` moves by ~0.2, loss falls on all nets).

**What precision does not fix.** The ~1000× amplification is a conditioning property of
these networks; fp32 keeps the starting error small but does not change it. Consistent
with that, the *full* `fts_in.grad` under bf16 autocast differs from fp32 by ~1e-2 on
the 2D nets and by 0.3 – 0.9 (relative) on `cnn3d`, because the gradient reaching the
likelihood has passed through the half-precision trunk. The likelihood path is as exact
as it can be; the gradient it receives is not.

**Still to do / test:**

1. ~~A real AMP training run~~ -- done, section 8. bf16 reproduces fp32's learnt
   likelihoods; fp16 differs only through `GradScaler`'s skipped steps.
2. A 2D AMP run, and longer / larger 3D runs (the 25-epoch OrganMNIST3D run is small).
3. Gradient noise on `fts_in` under AMP could also be tempered with a larger
   KL/alignment weight or a lower learning rate for the likelihood parameters (a
   separate optimizer param group) -- a modelling choice, not an implementation one.
4. Never store `fts_in` in half precision (e.g. `model.half()` / `model.bfloat16()`);
   if a whole-model cast is ever needed, cast the `IrrepsMapFourierBLact` submodules
   back to fp32 afterwards. `normalise_batched` casts its inputs to the grid matrices'
   dtype, so the computation would still be fp32 if those stay fp32 -- but the
   parameter updates would not be.

---

## 8. A real 3D AMP training run: `medical_mnist2d.py`

`medical_mnist2d.py` has always trained with fp16 autocast + `GradScaler`
(`USE_AMP = True`). It now takes `--amp {fp16,bf16,off}` (default `fp16`, the original
behaviour; the scaler is only used for fp16) and `--save_stats PATH`, which writes
per-epoch/per-step timings, data-loader wait, peak memory, accuracies, the `GradScaler`
scale per step, and every layer's learnt likelihood (`fts_in`, `fts_out`, and the
normalised density on the irrepmap's own group grid).

Setup: OrganMNIST3D (971 training volumes, 28³), learnable SO(3), the script's defaults
(25 epochs, batch 32, Adam 1e-3, `-L 2 -L_out 4`, KL 1 / 1, alignment 5), runs strictly
sequential on one H100 with `nvidia-smi` sampled every 200 ms. A seed fixes
initialisation and data order, so same-seed runs are paired. Needs `medmnist`, which is
not in the venv (installed into a separate `--target` directory on `PYTHONPATH`).

**Efficiency** (after 3j/3k; steady-state training step, epoch-first steps excluded):

| run | step | samples/s | epoch (train) | peak alloc | GPU util (mean / when busy) | power |
|---|---|---|---|---|---|---|
| fp32 | 60.3 ms | 531 | 2.67 s | 5792 MiB | 22% / 43% | 171 W |
| fp16 + GradScaler | 59.3 ms | 540 | 2.68 s | 5304 MiB | 20% / 40% | 164 W |
| bf16 | 58.0 ms | 551 | 2.62 s | 5304 MiB | 21% / 42% | 167 W |
| fp16, before 3j | 111 ms | 288 | 4.3 s | 3605 MiB | 21% / 35% | 158 W |

* **AMP buys almost nothing here** (≤4% speed, 8% memory): the step is CPU/launch-bound
  (the GPU is busy ~40% of the time even during training), the convs are small, and the
  fused basis maps -- deliberately fp32 -- dominate memory, not activations.
* **Training is ~30% of a run's wall time** (67 of 225 s). The one-off fused-map build on
  the first step costs 41 s (most of it the coeff-level probes: ~72k reference
  `coeff` calls at `-L_out 4`); startup, model construction, per-epoch evaluation and
  logging the rest. The data loader never stalls (~1 ms wait per step).
* The script itself syncs every step (`loss.item()`, `calc_accuracy`) and accumulates
  the KL tensors into `running_kl_loss` with their graphs attached; minor at this size.

**Learnt likelihoods.** Total-variation distance between the per-layer densities
(0 = identical, 1 = disjoint), averaged over the 6 layers. For scale, the fp32 seed-1
layers are at TV 0.04-0.11 from uniform.

| comparison | mean TV |
|---|---|
| fp32 vs fp32, same seed (nondeterminism floor) | 0.001 |
| fp32 seed 1 vs seed 2 (seed-to-seed) | 0.072 |
| **bf16 vs fp32**, seed 1 / seed 2 | **0.004 / 0.005** |
| fp16 vs fp32, seed 1 / seed 2 | 0.042 / 0.043 |
| fp32 that skips exactly fp16's skipped steps vs fp32, seed 1 | 0.043 |
| fp16 vs that skip-control, seed 1 | **0.003** |
| bf16 vs fp32 before 3j (maps baked in bf16), seed 2 | 0.021 |

* **bf16 reproduces fp32's learnt likelihoods** to within ~4× the nondeterminism floor
  and ~15× below seed-to-seed variation.
* **fp16's difference is entirely `GradScaler`, not precision.** The scaler starts at
  2¹⁶ and skips the update on every overflow: steps 0, 1, 23, 50 (seed 1) and 0-3, 35
  (seed 2) of 775. An fp32 run that skips exactly those steps reproduces fp16's
  likelihoods to TV 0.003. Skipping the first updates shifts the whole trajectory, and
  the learnt likelihood at 25 epochs is sensitive to the early trajectory (seed-to-seed
  0.072). It is a perturbation within seed variance, not a bias -- but for paired
  comparisons, prefer bf16, or `GradScaler(init_scale=2**10)` (or similar) to avoid the
  early skips.
* Baking the maps in half precision (before 3j) did measurably move the likelihoods
  (bf16 seed 2: 0.021 → 0.005).
* **Accuracy** is within seed noise everywhere: test accuracy at best validation
  0.846-0.867 across all runs.

Raw data: `--save_stats` files and `nvidia-smi` traces were kept in the session scratch
directory; re-run with the command above to regenerate.

---

## 9. Larger convolutions: when does AMP pay off?

`bench_amp_scaling.py`: the same 3D model as section 8 with `channels` (the script's
`-c`) scaling the copies of every field type -- convolution FLOPs grow ~quadratically,
the learnable-basis work does not. Full training step (task + KL + alignment, scaled
backward, Adam), learnable layers; fixed equivariance in fp32 for reference; cuDNN
defaults (fp32 convs may use TF32, as in the script).

| ch | batch | params | fixed fp32 | learnable fp32 | fp16 | bf16 | speed-up fp16 / bf16 | peak mem fp32 → AMP |
|---|---|---|---|---|---|---|---|---|
| 1 | 32 | 0.45M | 30.7 ms | 57.5 ms | 56.4 ms | 55.3 ms | 1.02× / 1.04× | 4.6 → 4.5 GiB |
| 1 | 128 | 0.45M | 89.4 | 117.8 | 103.2 | 105.2 | 1.14× / 1.12× | 6.1 → 4.7 |
| 4 | 32 | 6.8M | 91.3 | 123.3 | 102.9 | 101.4 | 1.20× / 1.22× | 6.8 → 5.4 |
| 4 | 128 | 6.8M | 333.5 | 365.5 | 289.4 | 289.0 | 1.26× / 1.26× | 13.5 → 10.3 |
| 8 | 32 | 27.3M | 212.0 | 265.9 | 182.8 | 180.0 | 1.45× / 1.48× | 9.7 → 7.7 |
| 8 | 128 | 27.3M | 806.1 | 859.9 | 601.0 | 598.9 | 1.43× / 1.44× | 24.4 → 18.3 |
| 16 | 32 | 109M | 514.6 | 648.8 | 375.9 | 374.2 | 1.73× / 1.73× | 16.4 → 13.1 |
| 16 | 128 | 109M | 2025 | 2156 | 1315 | 1308 | 1.64× / 1.65× | 46.1 → 34.2 |

* **AMP pays off once the convolutions dominate**: from ~1.0× at the experiments'
  current size to ~1.7× at 16 channels, and up to 26% less memory (2% at the smallest size). fp16 and bf16 are
  equally fast everywhere (within 2%), so bf16 -- which needs no loss scaling and
  reproduces fp32's likelihoods (below) -- is the better choice.
* **Learnable vs fixed, fp32**: the absolute overhead grows with width (+27 ms at
  ch 1, +54 at ch 8, +134 at ch 16, batch 32) while staying a shrinking fraction at
  larger batch (+6% at ch 16 / batch 128). Profiled at ch 8 / batch 32: the extra GPU
  time is mostly `bmm` (~26 ms/step) -- the weights×basis contraction forward and its
  backward w.r.t. the *basis*, which the fixed path never computes (it is needed only
  for the likelihood coefficients) -- running as full-fp32 SIMT GEMMs, because PyTorch
  leaves TF32 off for matmuls by default (it is on for convolutions); plus ~10 ms of
  direct-sum gathers/scatters (`index_select` / `index_add`). See section 6.

**Real run at `-c 8`** (`medical_mnist2d.py`, OrganMNIST3D, seed 1, otherwise as section 8):

| | step | samples/s | epoch (train) | wall | peak alloc | GPU busy | power | test acc (best val) |
|---|---|---|---|---|---|---|---|---|
| fp32 | 270.3 ms | 118 | 9.66 s | 629 s | 9584 MiB | 80% | 285 W | 0.871 |
| fp16 | 184.9 ms | 173 | 7.35 s | 545 s | 7641 MiB | 69% | 235 W | 0.880 |
| bf16 | 183.5 ms | 174 | 7.26 s | 544 s | 7641 MiB | 70% | 235 W | 0.871 |

At this width the step is GPU-bound (busy 80% of the time vs 43% at `-c 1`) and AMP
cuts it by ~1.47×; wall time only by 13%, because build, evaluation and logging do not
shrink. Learnt likelihoods: **bf16 vs fp32 TV 0.003** (same as at `-c 1`);
**fp16 vs fp32 TV 0.011**, with the scaler again skipping steps 0, 1, 2, 30.
An fp32 run skipping exactly those steps matches fp16 to TV 0.003 (and differs from
plain fp32 by 0.012): again all of fp16's difference is the loss scaler, none of it
precision. Recommendation unchanged: **bf16** for these experiments.


---

## 10. Point-cloud convolutions: `escnn2/pointconv`

`escnn2.pointconv.R2PointConv` / `R3PointConv`: escnn's point convolutions
(`escnn.nn.R2PointConv` / `R3PointConv`, same classes, arguments and methods; they
subclass PyTorch Geometric's `MessagePassing`, `aggr="mean"`) with escnn2's
`learnable_eq`, `layer_id`, `L`, `L_out`, `normalise_basis`, plus an optional
`out_coords=` for edges into a different (e.g. down-sampled) set of nodes.
Dependencies installed in the venv: `torch_geometric` 2.8.1, `torch_scatter`,
`torch_cluster` (wheels for torch 2.5 + cu124).

**Why it needed new machinery.** The filters are sampled at the edge offsets, which
change every forward pass -- also for fixed equivariance. Everything escnn2 had cached
or fused was keyed on a fixed sampling grid and would have been rebuilt on every call.
And escnn evaluates the full basis at every edge (`E × O × I × K` values), which for
a learnable degree of equivariance (~50× more basis elements than the equivariant
basis) does not fit in memory beyond ~10k edges.

**The harmonic probe.** The sampled basis is the harmonics at the points (Gaussian
rings × spherical/circular harmonics, `basis.compute_harmonics`) followed by a chain
of *linear* steps -- coefficients (Clebsch-Gordan / irrep maps), padding, change of
basis, mask, normalisation. Feeding that chain an identity "probe" instead of sampled
harmonics gives `basis(P) = Y(P) @ basis(probe)`, exactly (≤3e-7 for every group,
fixed and learnable, `test_pointconv.py` test 1). The probe has a fixed identity, so
the whole existing fusion stack (basis-level → direct-sum → coeff-level, budgets, fp32
guards) applies to it unchanged; nothing is rebuilt across clouds (test 5).
`(j, ring)` channels removed by the frequency cutoff / `basis_filter` are pruned
(`H'`, from the basis attributes).

**Factorised messages** (`escnn2/pointconv/factorised.py`). With
`D = BlocksBasisSampler.expand_on_probe(weights)` (`H' × O × I`, independent of the
points; cached in eval mode) and `Y` the harmonics at the edge offsets (`E × H'`):

```
y_i = mean_{e: j→i} Σ_h Y[e,h] D[h] x_j
    A (O ≲ I):  Z = x @ D,  y = S @ Z      S[i, j·H'+h] = Σ_{e: j→i} Y[e,h]/deg(i)   (sparse CSR)
    B (I < O):  P = Y ⊗ x[src],  y = (S_e @ P) @ D                                  (S_e[i,e] = 1/deg(i))
```

chosen by FLOP estimate; per-edge filters are never formed. The same code serves fixed
and learnable layers, so the learnable overhead is building `D` (and the batched
normalisation). `FACTORISED_POINTCONV = False` (in `rd_point_convolution.py`) runs
escnn's per-edge computation through `propagate` instead -- bit-identical to escnn.

**Correctness** (`benchmarks/test_pointconv.py`, all pass): probe identity (R3: SO(3),
O(3); R2: SO(2), O(2), C8, D4; fixed and learnable); factorised vs per-edge reference for
mean/add, both orders, bipartite, duplicate edges, self-loops, isolated targets, with
gradients w.r.t. inputs, weights and `fts_in` (≤7e-7); parity with escnn's layers
(≤1.3e-7 factorised, 0 via `propagate`); equivariance (≤8e-8 fixed and learnable at
uniform λ; ~0.3 with a non-uniform λ, as it should); no rebuilds; AMP; layer ids shared
with the grid convolutions (no λ collisions).

**Speed** (`bench_pointconv.py`, one SO(3) layer between `channels` copies of the
frequency-≤1 regular representation, k-NN graph, forward + backward):

| ch | edges | escnn | escnn2 fixed | escnn2 learnable | learnable, escnn's per-edge way |
|---|---|---|---|---|---|
| 2 | 10k | 8.3 ms / 717 MiB | 6.7 ms / 75 MiB | 5.9 ms / 586 MiB | 285 ms / 42 GiB |
| 8 | 100k | 64 ms / 7.0 GiB | 7.4 ms / 216 MiB | 6.7 ms / 723 MiB | out of memory |
| 8 | 1M | 733 ms / 73 GiB | 14.3 ms / 4.9 GiB | 13.5 ms / 5.4 GiB | out of memory |

Fixed equivariance is ~50× faster than escnn at 1M edges with 15× less memory, and the
learnable layer costs the same as the fixed one.

**Network and training.** `networks/networks_point.py::SteerablePointNet`
(farthest-point-sampled centres + radius graphs, `escnn2/pointconv/graph_utils.py`;
bipartite convolutions into the centres; `IIDBatchNorm1d` + a gated non-linearity
(`GatedNonLinearityUniform`; `activation="fourier"` gives the original `FourierELU`, see
section 12); a last
convolution to invariant fields, mean pooling, MLP head; input fields a constant and the
surface normal) and `experiments/modelnet_points.py` (conventions of
`medical_mnist2d.py`; PyTorch Geometric's `ModelNet` with per-epoch point sampling;
`--rot_train` / `--rot_test` none / z / so3; evaluates on aligned and rotated test sets).
Edge offsets are divided by each level's radius and the filters use rings in [0, 1]: with
escnn's grid-unit defaults (cutoff 3·r), small radii would leave the filters
frequency ≤ 1.

**ModelNet10 runs** (`modelnet_points.py`, 50 epochs, 1024 points, batch 32, bf16 unless
noted, channels 4, `-L 2 -L_out 2`, KL 1 / 1, alignment 5; trained on aligned clouds
unless noted; test accuracy at the last epoch on aligned and on SO(3)-rotated test clouds):

| run | params | aligned | SO(3)-rotated | step | epoch | peak |
|---|---|---|---|---|---|---|
| fixed SO(3) | 30k | 0.796 | 0.735 | 26.2 ms | 3.6 s | 201 MiB |
| learnable SO(3) | 556k | **0.921** | 0.176 | 25.7 ms | 3.6 s | 1257 MiB |
| no equivariance (trivial) | 380k | 0.914 | 0.171 | 21.9 ms | 3.1 s | 284 MiB |
| learnable SO(3), SO(3)-augmented training | 556k | 0.807 | **0.794** | 26.3 ms | 3.6 s | 1257 MiB |
| learnable SO(3), fp32 | 556k | 0.922 | 0.192 | 25.1 ms | 3.5 s | 1398 MiB |

* **On aligned data the learnable model drops rotation equivariance**: it matches the
  non-equivariant baseline (0.921 vs 0.914 aligned) and, like it, fails on rotated clouds;
  its likelihoods are nearly delta-shaped (TV 0.97 from uniform in every layer). ModelNet
  is canonically aligned, so this is what a learnt degree of equivariance should do.
* **With SO(3)-augmented training it stays (globally) invariant**: 0.807 / 0.794, the
  best rotated accuracy of all runs (fixed SO(3): 0.735). The deeper layers stay near
  uniform (TV 0.06, 0.03 from uniform), the first two break equivariance partially
  (0.59, 0.51).
* **Learnable costs the same as fixed per step** (25.7 vs 26.2 ms); the extra memory is
  the learnable basis (556k vs 30k weights). bf16 vs fp32 learnt likelihoods: TV 0.002.
* The fixed SO(3) network loses 6 points between aligned and rotated test clouds although
  the architecture is invariant to 4.8e-4 (relative logit change under random rotations,
  at initialisation; 8e-5 with a 200-point FourierELU grid instead of 40): the
  grid-based non-linearity is the main approximation and its error grows with training.
  Investigated in section 12: it is enough leakage for a "fixed" network to learn
  orientation-dependent labels, so the point networks now default to a gated
  non-linearity (exactly equivariant). The runs in this table used `FourierELU`.
* **The KL regulariser went negative for these runs** (−4 to −8.7 for the aligned runs'
  layers): investigated and fixed in section 11. The runs above used the legacy
  estimator; with the fix the aligned-training likelihoods no longer collapse.
* Absolute accuracies are modest (small network, 50 epochs); the runs check that the
  pipeline works and compare variants, not state of the art.
* **Pitfall: the radius graph depends on the device.** `radius_edges` keeps at most
  `max_num_neighbors` (32) neighbours per centre.
  - *GPU:* `torch_cluster` keeps the first 32 in point-index order. That is deterministic and
    unaffected by rotations, although it is not the 32 nearest.
  - *CPU:* it searches a spatial tree, so which 32 survive depends on the coordinates. Rotating
    the cloud then changes the graph: about 10% output change under a rotation for networks
    that are invariant to 5e-6 when nothing is cut off. A model trained on the GPU also sees
    different neighbourhoods on the CPU: reloaded orient / chiral models scored chance there
    (0.34–0.52 against 0.89–1.00).
  - *Consequence:* train and evaluate on the GPU (`functional.py` refuses to run without
    one). A device-independent choice, the k nearest within the radius, would fix this but
    changes the trained models.


---

## 11. The KL regulariser: diagnosis and fix

`IrrepsMapFourierBLact.kl_divergence` returned negative values (−4 to −8.7) for the
ModelNet runs of section 10. A KL divergence is ≥ 0.

**What the legacy estimator computes.** With logits `ℓ = A·fts_in` on the
normalisation grid, density `p = exp(ℓ − z)` (mean 1 under the Haar measure) and
`fts_out` the least-squares fit of `p` (`Ainv`), it returns
`fts_out·fts_in − z − fts_out·q + z_q`, i.e. it assumes `fts_out·fts_in = ⟨p, ℓ⟩`. That
holds when the grid is an exact quadrature rule for the band (`AᵀA/N = I`).

**Where it is exact and where not** (`AᵀA/N` on each group's normalisation grid):

| groups | grid | max \|AᵀA/N − I\| |
|---|---|---|
| SO(2), O(2), C_N, D_N (all L) | regular / all elements | ≤ 1e-7 |
| SO(3), O(3) | Thomson, 71–661 points | 0.05 – 0.15 |

On the 2D and finite groups the legacy estimate *is* the exact discrete KL on the grid
(non-negative). On SO(3)/O(3) two things go wrong:

1. **A runaway in a direction the likelihood does not depend on.** The trivial
   coefficient `c₀ = fts_in[0]` is a constant offset of the logits; the softmax -- and
   the true KL -- ignore it (it adds `c₀` to `⟨p, ℓ⟩` and to `z`). The estimate instead
   contains `c₀·(fts_out[0] − 1)`, and the grid's least-squares `fts_out[0]` (the
   likelihood's mean, exactly 1 in theory) is not 1: 0.54 for the peaked ModelNet layers,
   0.73–1.06 for random moderate ones. Its gradient w.r.t. `c₀` is `fts_out[0] − 1`
   (verified by autograd), constant in sign, nothing else in the loss depends on `c₀`,
   and Adam normalises the step -- so `c₀` drifts at ~lr per step, without bound. In
   every 3D run it went from 1 to 4.5 – 5.9 in 50 epochs (or down, 0.07, when the sign
   flips) and drags the "KL" negative even for nearly uniform likelihoods.
2. **Aliasing for peaked likelihoods.** 71 points for 35 coefficients (SO(3), L=2)
   cannot resolve a near-delta: the least-squares `fts_out` aliases, `fts_out·fts_in`
   underestimates `⟨p, ℓ⟩` (12 vs 21), and the estimate goes negative even with `c₀`
   reset to 1.

Against the continuous KL (Monte Carlo, 200k Haar samples), fts_in of a trained layer
scaled from nearly uniform to peaked: legacy −0.06 / −1.8 / −8.7 where the truth is
0.007 / 3.3 / 5.6.

**Fix: a quadrature estimator** (`KL_ESTIMATOR` in `escnn2/kernels/irreps_mapping.py`).
`KL(p‖q) = Σ_g p_g log(p_g/q_g)` over `KL_QUADRATURE_POINTS = 16384` fixed Haar points
(seeded; sampling matrix built in one batched step by `sampling_matrix_so3`, shared by
layers with the same group and band), `p_g` the softmax of the logits there. A discrete
KL: non-negative, independent of `c₀` (value and gradient), and within ~5% of the
continuous KL up to KL ≈ 7 (16384 points cap it at log 16384 = 9.7; 4096 points were
not enough for the most peaked O(3) case). The previous layer's likelihood is treated as
constant, as before.

* `KL_ESTIMATOR = "auto"` (default): quadrature where the normalisation grid is not an
  exact quadrature rule (SO(3), O(3)), legacy where it is (2D and finite groups) -- so 2D
  results are **bit-identical** to before.
* `KL_ESTIMATOR = "legacy"`: the original estimator everywhere, to reproduce earlier runs.
  Command-line flag **`--legacy_kl`** in `medical_mnist2d.py` and `modelnet_points.py`
  (recorded in the run config as `kl_estimator`).
* `KL_ESTIMATOR = "quadrature"`: the new estimator everywhere.

Test: `benchmarks/test_kl_divergence.py` (estimator choice, legacy flag reproduces the
original values exactly, 2D unchanged, non-negativity and agreement with the continuous
KL for the uniform prior and between layers, `c₀` invariance).

**Cost.** None to speak of: normalisation + KL terms of 4 SO(3) layers forward+backward
1.57 ms (quadrature) vs 1.89 ms (legacy) per step; the shared grid takes ~0.9 s to build
once. Training steps unchanged (table below).

**Effect on training** (paired runs, same seed / data order / initialisation; single
seeds):

| run | KL | accuracy | layers' TV from uniform | true KL to uniform | c₀ after training |
|---|---|---|---|---|---|
| ModelNet10, aligned training | legacy | aligned 0.921, rotated 0.176 | 0.97 (collapsed) | 4.7 – 5.6 | 5.8 – 5.9 |
| | **quadrature** | aligned 0.926, rotated 0.191 | 0.06 – 0.11 | 0.01 – 0.04 | 0.81 – 0.91 |
| ModelNet10, SO(3)-augmented | legacy | aligned 0.807, rotated 0.794 | 0.59, 0.51, 0.06, 0.03 | 0.92, 0.66, 0.01, 0.002 | 4.5 – 5.8 |
| | **quadrature** | aligned 0.798, rotated **0.813** | 0.07, 0.06, 0.05, 0.02 | ≤ 0.014 | 0.79 – 0.90 |
| OrganMNIST3D (SO(3), L 2 / L_out 4, bf16) | legacy | val 0.979, test 0.847 | 0.04 – 0.11 | 0.006 – 0.052 | 0.07 – 2.2 |
| | **quadrature** | val 0.984, test 0.859 | 0.04 – 0.10 | 0.005 – 0.049 | 0.96 – 0.99 |

* **The collapse of the likelihoods on aligned ModelNet was an artifact of the broken
  regulariser** (which rewarded peaking): with the correct KL the model reaches the same
  aligned accuracy with a likelihood close to uniform. Even this mild breaking is enough
  to lose rotation robustness.
* **On SO(3)-augmented data the spurious early-layer breaking disappears**: all layers
  stay near uniform and rotated accuracy is slightly higher.
* **OrganMNIST3D is essentially unchanged**: its likelihoods stay moderate, where the
  legacy estimate was close to the truth (accuracy difference within seed noise).
* Step times identical (OrganMNIST3D 57.8 vs 57.8 ms; ModelNet 25.7 vs 26.2 ms).

**Not addressed.** The coarse SO(3)/O(3) normalisation grid also aliases `fts_out` -- the
coefficients the *kernels* use -- for strongly peaked likelihoods (`fts_out[0]` = 0.54
instead of 1 above). With the corrected KL the likelihoods stay moderate, where this is
small, but a denser normalisation grid (it is `N = 2·dim` of the band-limited regular
representation, 71 points for SO(3) at L=2) would be the principled fix. It changes the
model's definition, so it was left alone. Section 12 measures the effect on the
likelihood the layers actually use and finds that `-L_out 4` (with `-L 2`) largely fixes it.


---

## 12. The learnt degree of O(3) equivariance on 3D tasks: findings and recommended setup

Runs from 2026-10-20 on MedMNIST3D (`medical_mnist2d.py`, 3D CNNs), ModelNet10/40
(`modelnet_points.py`), and ShapeNet part segmentation, QM9 and two synthetic tasks
(`point_tasks.py`), all learnable O(3) (`-g O3 --learn_eq`, KL 1 / 1, alignment 5, bf16).
The analysis scripts, per-run tables and an HTML report with sphere plots live outside the
repo in `/gpfs/work3/1/hpmlprjs/partial_escnn/analysis` (README there; `sbatch
run_analysis.sh` regenerates everything from `/gpfs/work3/1/hpmlprjs/partial_escnn/runs`).

### Recommended setup

| setting | recommendation | why (details below) |
|---|---|---|
| non-linearity of point networks | gated (`--activation gated`, the default) | `FourierELU` on a 40-point grid leaks enough non-equivariance that a "fixed" O(3) network learns orientation labels |
| `-L` / `-L_out` | `-L 2 -L_out 4`, i.e. `L_out` ≥ 2 `L` (pass `-L_out 4` to `point_tasks.py` / `modelnet_points.py`, whose default is 2; `medical_mnist2d.py` already uses 4) | at `L_out 2` the likelihood the layers use is not a density for peaked layers; `L_out 6` gave nothing more on ModelNet10; `L 4 / L_out 4` runs away (λ(e) 57, used likelihood down to −6.6) |
| `--eq_warmup` | about 10–20% of the epochs | removes the unneeded breaking on SO(3)-augmented ModelNet10 (4 and 16 channels), stabilises chiral and improves QM9, without costing accuracy where breaking helps; **not sufficient** for wide (16-channel) SO(3)-augmented ModelNet40 |
| likelihood normalisation | `square` (`--likelihood square`) where interpretability matters; `grid` stays the default | `square` keeps λ equal to what the layer uses and matched or beat `grid` on 5 of 6 tasks (not chiral, open); `quadrature` and `smoothed` let the exact density run away (section 13) |
| `--eq_wd` | 0 (off) | shrinks every likelihood towards uniform but does not separate useful from useless breaking |
| `--class_fn` | 0 (off) | removes the arbitrary axis, but one run diverged (λ(e) = 78) |
| KL estimator | the default (`auto`, quadrature for SO(3)/O(3)) | section 11 |
| width (`-c`) | 16 when comparing with fixed equivariance | with 4 channels the fixed baseline is weak, inflating the learnable-over-fixed gap |

The defaults of the scripts were left unchanged so earlier runs stay reproducible.

**Interpreting the learnt likelihood:**
- **Exact density versus λ_eff.** Read λ through the exact, Haar-normalised density
  exp(A·`fts_in`) / mean, and check that λ_eff = A·`fts_out` (what the layers use) agrees:
  mass ≈ 1, no negative values.
- **eq(h) = 1 − TV(λ, λ(h⁻¹·)).** This measures the degree of equivariance to an element h:
  a layer is exactly h-equivariant iff λ(h⁻¹g) = λ(g), for λ the likelihood the layer uses (for
  runs before the Fourier-convention fix that is λ_layer, not the normalised λ: section 15).
  Report it for small and large
  rotations, mirrors and the inversion. The share of mass on the reflection half alone is
  misleading (it stays 0.5 while reflection equivariance is broken).
- **Compare λ within one architecture.** How far λ moves depends on how cheaply the rest of
  the network amplifies a small symmetry-breaking signal, not only on what the task needs.
  Pair it with a functional check (the change of the features under rotation, relative to
  their spread over samples).
- **The axis is often arbitrary.** A preferred rotation axis is only meaningful if it is
  reproducible across seeds: on rotation-symmetric data the loss is invariant under
  conjugating λ, so a one-axis λ picks its axis at random.

### Findings

**1. `FourierELU` broke the "fixed" baseline.**
- *Symptom.* A fixed O(3) `SteerablePointNet` reached 100% on `synthetic_orient`, whose label
  is an orientation (chance 33%), and the learnable runs then kept λ uniform.
- *Cause.* At initialisation the logits changed under rotation by as much as they vary
  between clouds (relative 3e-3). The convolutions alone are invariant to 1e-7; the leak is
  the 40-point `FourierELU` (5× smaller at 200 points).
- *Fix.* With `GatedNonLinearityUniform` the networks are invariant to 1e-6–2e-5 of the
  output spread, and the fixed network is at chance.

**2. Results per dataset** (first round: 4 channels, `-L_out 2`, gated, no warm-up). Test
metric for fixed → learnable (two seeds); min eq(rot 90°) over the layers:

| task | fixed O(3) | learnable O(3) | rotated test (learnable) | eq(rot 90°), first → least equivariant layer |
|---|---|---|---|---|
| synthetic orient (label = rod axis) | 0.33 | 1.00 | – | 0.99 → 0.98 |
| synthetic chiral (label = handedness) | 0.51 (SO(3): 0.85) | 0.89 / 0.75 | – | 0.86 → 0.81 |
| ModelNet10 | 0.75 | 0.91 / 0.92 | 0.18 | 0.89 → 0.82 |
| ModelNet40 | 0.66 | 0.87 | 0.12 | 0.80 → 0.62 |
| ShapeNet (instance mIoU) | 0.56 | 0.72 | 0.28 | 0.73 → 0.50 |
| QM9 gap (MAE meV, lower is better) | 213 | 271 / 292 | 308 / 328 | 0.68 → 0.51 |
| OrganMNIST3D | 0.51 | 0.83 / 0.91 | – | 0.93 → 0.86 |
| Nodule / Adrenal / Fracture MNIST3D | 0.85 / 0.77 / 0.50 | same | – | ≥ 0.94 |
| Vessel / Synapse MNIST3D | 0.90 / 0.71 | 0.91–0.93 / 0.73 | – | 0.95 → 0.91–0.93 |

- *Where breaking pays, λ breaks.* Small rotations stay most equivariant, and breaking grows
  with depth in the point networks. In the MedMNIST3D CNNs the middle layers break most.
- *Where it doesn't help, λ stays near uniform* (Nodule, Adrenal, Fracture).
- *How these compare with the literature.* MedMNIST3D accuracies are at benchmark level.
  The 4-channel point networks are well below the literature (QM9 gap about 30–50 meV;
  ShapeNet about 85 mIoU; rotation-invariant ModelNet40 about 86–92%), so the point-cloud λ
  results are from underfitting models.

**3. The normalisation at `L_out 2`.** `FTSoftmaxNormalisation` takes the softmax on its grid
and fits it back by least squares at `L_out`, and the softmax of a band-limited function is
not band-limited:

| likelihood the layer uses (λ_eff), least equivariant layer | `L_out 2` | `L_out 4` |
|---|---|---|
| ModelNet40, mass / min | 0.855 / −2.71 | 0.989 / −0.75 |
| ShapeNet, mass / min | 0.866 / −3.14 | 0.988 / −0.92 (seed 1: 0.991 / −0.16) |
| QM9, mass / min | 0.96 / −1.90 | 1.00 / +0.26 |
| MedMNIST3D (script default `L_out 4`) | – | 1.000 / ≥ +0.61 |

- *At `L_out 2`* the peaked layers average their kernels with a signed weight function that
  has lost up to 14% of its mass, and is less equivariant than the density suggests
  (ShapeNet last layer: eq(rot 90°) 0.19 instead of 0.46).
- *`L_out 4` fixes most of it and improves accuracy:* chiral 0.89 / 0.75 → 0.97 / 0.89,
  ModelNet10 0.91 → 0.93, ModelNet40 0.868 → 0.884, QM9 271 / 292 → 240 / 240 meV.
  `L_out` also enlarges the layer's function space (more irreps enter the c^{jj'}), so part of
  the gain may come from that.
- *Why `L_out` matters at fixed `L`.* With `L 2` the logits are a degree-2 function, but their
  softmax exp(logits) / Z is not band-limited: the sharper λ, the more of its power sits at
  l = 3, 4, …. Truncating that at `L_out 2` has three effects:
  - it halves the peak (ModelNet40 last layer: λ(e) 28.7 exact, 15.4 used);
  - it rings negative;
  - the least-squares fit on the Thomson grid, which is not an exact quadrature, leaks the
    unrepresentable content into the trivial coefficient (the mass loss).

  Truncation commutes with group translations, so a point-like peak stays at the identity.
  An elongated λ can have its mode moved: QM9's one-axis band peaks at 31° after truncation.
  The alignment loss cannot see this, because it reads `identity_val` from the exact softmax
  on the grid while the kernels use the truncated λ_eff. At `L_out 4` (ModelNet40) the used
  λ has peak 25.1 against 28.0 exact, TV 0.07 between them (0.22 at `L_out 2`).
- *`L_out 6`* (with `L 2`, ModelNet10) gave the same accuracy and λ as `L_out 4`.
- *Unaffected:* `fts_in[0]` (the trivial coefficient) cancels in the softmax. It drifts
  numerically (to −1.1 … +1.0), which is harmless.

**4. Tiny deviations can suffice (amplification).**
- *Observation.* On `synthetic_orient` the learnable network gets 100% with eq ≥ 0.98, yet as a
  function it is far from invariant: rotation explains 91% of the variance of the head's
  input, and rotated accuracy is at chance.
- *Mechanism.* The head's batch norm rescales the small leak (mean gain 76, against 17–24 on
  harder tasks).
- *Without head batch norm* (`--no_head_bn`) λ breaks about 8× more (1 − eq(rot 90°) 0.155
  against 0.020).
- *With label-independent nuisance variation* (`synthetic_orient_nuisance`) λ breaks about 3×
  more.
- *Same on aligned ModelNet10:* with `--eq_wd 10` λ stays near uniform (eq 0.97), yet the
  network keeps its accuracy (0.92) and is just as non-invariant (rotated 0.20).

**5. Failure cases and the regulariser sweep** (ModelNet10, `-L_out 4`, 2 seeds; least
equivariant layer; axis = largest eigenvalue of the axis second moment, 1/3 = no preferred
axis):

| variant | aligned: test / rotated | aligned: eq(rot 90°) | augmented: test (≈ rotated) | augmented: eq(rot 90°) | augmented: axis |
|---|---|---|---|---|---|
| none | 0.93 / 0.19 | 0.83 | 0.79 | 0.36–0.46 | 0.68–0.70 |
| `--eq_wd 1` | 0.92–0.93 / 0.19 | 0.90 | 0.77–0.78 | 0.66 | 0.52–0.57 |
| `--eq_wd 10` | 0.91–0.92 / 0.20–0.24 | 0.97 | 0.77–0.78 | 0.97–0.99 | 0.34 |
| `--eq_warmup 10` | 0.92–0.93 / 0.20–0.22 | 0.82–0.85 | 0.77–0.79 | 0.84–0.89 | 0.34 |
| `--class_fn 1` | 0.92–0.93 / 0.18–0.20 | 0.86 | 0.75–0.77 | 0.46 / 0.75 (one run diverged) | 0.34–0.36 |
| all three | 0.92–0.93 / 0.20–0.23 | 0.92 | 0.75–0.78 | 0.66 / 0.93 | 0.34–0.40 |

- *Without regularisation, SO(3)-augmented training breaks O(3) more than aligned training*,
  around one rotation axis that differs per seed, with no training or test benefit (train
  loss 0.593 against 0.610 fixed; accuracy equal to fixed).
- *The warm-up removes this:* λ stays near uniform with no preferred axis, at slightly lower
  training loss. Aligned training still breaks as before.
- *The breaking was an artefact of early training.* With Adam, each Fourier coefficient moves
  about lr per step whatever its gradient's scale, so λ moves while the weights are still
  random and is not pulled back later.
- *On QM9 the warm-up turns the failure into a gain* (MAE aligned / rotated, `-L_out 4`):

  | QM9 run | MAE (meV) | train loss | eq(rot 90°) | axis |
  |---|---|---|---|---|
  | fixed | 213 / 213 | 0.219 | – | – |
  | learnable | 240 / 277 | 0.23 | 0.72–0.79 | 0.47–0.52 |
  | learnable, `--eq_wd 1` | 231 / 266 | 0.223 | 0.86 | 0.44 |
  | learnable, `--eq_warmup 5` | **190** / 240 | 0.186 | 0.89 | 0.36 |

  The early-training instability was the problem (learnable val MAE 1189 meV at epoch 4,
  against 295 fixed). QM9's coordinate frames are not random, so some breaking helps on the
  aligned test set.

**6. Wider networks** (16 channels, 100 epochs, QM9 60, `-L_out 4`, no warm-up):
- *The fixed baseline improves a lot:* ModelNet10 0.75 → 0.82, ModelNet40 0.66 → 0.75.
  Learnable stays at 0.92 / 0.87–0.88, so the gap shrinks from 17 to 10 points (ModelNet10)
  and from 22 to 13 (ModelNet40).
- *Width does not fix the failure cases:* augmented runs still break around one axis (axis
  eigenvalue 0.64–0.74), and chiral seed 1 diverged (λ(e) 51, λ_eff min −6.6).
- *Where the wide networks do better:*
  - QM9: learnable beats fixed even without the warm-up (146–148 against 161 meV), with λ
    near uniform (min eq(rot 90°) 0.83, no preferred axis).
  - ShapeNet: learnable 0.76 against fixed 0.59 instance mIoU (aligned; 0.29–0.30 rotated).
- *With the warm-up (20% of the epochs):*
  - ModelNet40 aligned: unchanged (0.88; still strongly broken, λ(e) 45–53).
  - **SO(3)-augmented ModelNet40: the warm-up did not help (both seeds).** Accuracy 0.70 /
    0.74 against 0.74–0.75 without; λ broke as much or more (min eq(rot 90°) 0.06 / 0.23
    against 0.27–0.35, axis eigenvalue 0.58–0.76, used likelihood down to −4.7). So the
    warm-up is not a general fix for the augmented-data failure.
  - ShapeNet (seed 0): unchanged by the warm-up (0.756, eq(rot 90°) 0.63).
  - **SO(3)-augmented ModelNet10: the warm-up does help at 16 channels.** Rotated test accuracy
    0.82–0.83 (without: 0.79–0.80; fixed: 0.82), with λ near uniform (eq(rot 90°) 0.81, λ(e)
    2–3, no preferred axis). Without it, λ broke around one axis (eq 0.35–0.40, used likelihood
    negative).
  - QM9: MAE 142–143 meV (without: 146–148; fixed: 161), and much more invariant (rotated
    187–189 against 214–221 meV); λ closer to uniform (eq 0.91–0.92 against 0.83).
  - Chiral: stable (0.93 / 0.87, no preferred axis), whereas seed 1 without warm-up diverged
    (λ(e) 51).
  - Aligned ModelNet10: unchanged (0.91–0.92).

**Bandlimit of the likelihood** (with warm-up, ModelNet10 aligned / augmented and chiral):
- *`L 2 / L_out 6` equals `L 2 / L_out 4`:* same accuracy and λ.
- *`L 4 / L_out 4` (seed 0) lets the exact likelihood run away:* λ(e) 57 on ModelNet10, with
  the used likelihood down to −6.6 at the same accuracy (0.92). Its exact density looks fairly
  equivariant (min eq(rot 90°) 0.83) while the likelihood the layer uses is not (0.45).
  Chiral reaches 0.956, but its used likelihood is negative too (−1.4).
- *Rule of thumb:* keep `L_out` ≥ 2 `L`.
- *`L 4 / L_out 6` (seed 0) still runs away on aligned ModelNet10* (λ(e) 33, used likelihood down
  to −1.75; accuracy 0.909), consistent with the rule (`L 4` would need `L_out 8`).
  Augmented ModelNet10 stays near uniform at both `L 4` settings (0.79–0.80, eq 0.82); chiral
  0.85.
- *Second seeds agree:*
  - `L 4 / L_out 4` aligned ModelNet10: λ(e) 39, used likelihood down to −4.3, eq of the
    used likelihood 0.61 against 0.86 for the exact density.
  - Chiral seed 1 diverged: 0.61 accuracy, λ(e) 83, used likelihood down to −9.5.
  - `L 4 / L_out 6`: aligned 0.92 with λ(e) 23 and minimum −0.86; augmented 0.81; chiral 0.83.
  - Neither `L 4` setting beats `L 2 / L_out 4`.

**Open.**
- *Chiral.* `synthetic_chiral` still picks an axis with the warm-up (eq(rot 90°) 0.41, axis
  0.57 at `L 2 / L_out 6`; seed 1 does not). λ = 1 + c·det(g), which would break only
  reflections, is in the band limit but is not found.
- *Augmented data.* The breaking on SO(3)-augmented data is fixed by the warm-up on ModelNet10
  (4 and 16 channels), but not on wide ModelNet40 (both seeds). Section 13 suggests a reason:
  the softmax parameterisation has directions that sharpen λ beyond `L_out` without changing
  the layer. `--likelihood square` on wide augmented ModelNet40 has not been tested.

### Code added for this

- **Data and training scripts.**
  - `data/synthetic_points.py` (`SyntheticPoints`: `orient`, `orient_nuisance`, `chiral`).
  - `experiments/point_tasks.py` (synthetic tasks, ShapeNet, QM9; flags as in
    `modelnet_points.py`, plus `--max_steps`, `--npoints`, `--n_train`/`--n_test`,
    `--no_head_bn`).
- **Networks.**
  - `networks/networks_point.py::SteerablePointSegNet` (encoder–decoder with k-NN
    up-convolutions).
  - `activation` and `head_bn` options on both networks.
  - `escnn2/pointconv/graph_utils.py::knn_edges`.
- **Training options.**
  - `--activation`, `--save_model`, `--eq_wd`, `--eq_warmup`, `--class_fn` in both point
    training scripts.
  - Helpers `make_optimizer`, `drop_eq_grads`, `get_class_function_loss` in
    `experiments/util.py`.
- **Cluster.** `experiments/slurm/train.sh NAME SCRIPT args...` (gpu_h100, `--save_stats`
  into `/gpfs/work3/1/hpmlprjs/partial_escnn/runs`).
- **Fixes.**
  - `SingleBlockBasisSampler._direct_sum_fused` uses the harmonic probe when sampling on it
    (AssertionError for O(3) point convolutions over the basis-level budget;
    `test_pointconv.py` test 8).
  - `_BatchedFTSoftmaxFn` returns independent tensors, not views: `load_state_dict` copies
    into the `fts_out` buffers in place, which autograd forbids for views of a
    multi-output Function (regression check in `test_normalisation.py`).


---

## 13. Alternative normalisations of the likelihood (prototype)

Section 12 found that at `-L 2 -L_out 2` the likelihood the layers use, λ_eff =
A·`fts_out`, is not a density for peaked likelihoods. `-L_out 4` largely fixes this, but:
- **two independent errors are involved.** The least-squares fit on the coarse Thomson grid
  aliases, which costs mass and gives wrong low-order coefficients. Separately, the truncation
  at `L_out` of exp(band-limited logits), which is not band-limited, rings negative.
- **the layer only ever uses coefficients up to `L_out`,** so a softmax at `L_in` can describe
  a sharper λ than any layer can apply.

Three alternatives, selected by the module switch
`escnn2.kernels.irreps_mapping.LIKELIHOOD` (read when an irrep map is built; SO(3)/O(3)
only) and the CLI flag `--likelihood` of `point_tasks.py` / `modelnet_points.py`:

| mode | what | λ_eff |
|---|---|---|
| `grid` (default) | the original `FTSoftmaxNormalisation` | aliased, rings negative when peaked |
| `quadrature` | softmax on the 16384 fixed Haar points of the KL quadrature, least-squares projection there (almost exact), mass rescaled to exactly 1 | exact coefficients up to `L_out`; truncation ringing remains |
| `smoothed` | `quadrature`, then convolution with the de la Vallée Poussin kernel cos^{2 L_out}(θ/2) (rotation half, mass 1); per frequency l a factor σ_l = κ!(κ+1)! / ((κ−l)!(κ+l+1)!), κ = `L_out` | non-negative, mass 1, exactly band-limited; smoother than λ |
| `square` | λ = f² / E[f²], f band-limited at `L` (`fts_in` are f's coefficients), projected on the same points | non-negative, mass 1, exact for `L_out` ≥ 2 `L`; no softmax |

All modes:
- start exactly uniform (`square`: f ≡ 1, the same initial `fts_in`);
- give the alignment loss `identity_val` from the same function that is projected (for
  `square`, log λ(e) − log max λ);
- compute the quadrature KL from the mode's own density.

The new code is `QuadratureNormalisation` and `vallee_poussin_scales` in
`escnn2/kernels/fouriernonliniearity.py` and
`IrrepsMapFourierBLact._quadrature_normalisation`. The non-grid modes use plain autograd,
not the fused batched normalisation: about 30 ms per training step instead of 27.
`save_run_stats` records the mode per layer (`likelihood`).

**Tests** (`benchmarks/test_likelihood.py`, all pass):
1. Uniform at initialisation (≤ 4e-8).
2. λ_eff on 100k independent Haar points, for a peaked ModelNet40 likelihood (exact peak 28.8):

   | mode | `L_out 2` | `L_out 4` |
   |---|---|---|
   | grid | mass 0.85, min −2.7, peak 15.6, TV 0.22 | 0.99, −1.1, 25.3, 0.07 |
   | quadrature | 1, −1.2, 11.8, 0.14 | 1, −0.5, 22.5, 0.05 |
   | smoothed | 1, +0.47, 3.8, 0.20 | 1, +0.39, 6.3, 0.16 |

3. The smoothing factors equal the measured convolution of single Fourier modes with the
   kernel (≤ 0.02, Monte Carlo).
4. `square` reproduces f²/E[f²] for `L 1 / L_out 2` and `L 2 / L_out 4` (≤ 0.6%, no negative
   values).
5. Gradients reach `fts_in`; KL ≥ 0; alignment term finite.
6. A learnable `R3PointConv` is equivariant at initialisation in every mode (≤ 4e-9) and
   trains.

The default path is unchanged: `test_normalisation.py` and `test_pointconv.py` pass.

*Caveat for `smoothed`:* the projection on 16k Monte Carlo points carries a few percent of
sampling error for very peaked λ, so extremely peaked likelihoods can dip very slightly
below zero.

**Results** (`-L 2 -L_out 4`, warm-up 10 epochs (QM9: 5), two seeds where two values are
given; min over layers of eq(rot 90°) for the exact density and for the used likelihood
λ_eff; λ(e) of the exact density; minimum of λ_eff):

| task | mode | test (aligned / rotated) | eq(rot 90°) exact / used | λ(e) | min λ_eff |
|---|---|---|---|---|---|
| ModelNet10 | grid | 0.923, 0.928 / 0.20, 0.22 | 0.82–0.85 / same | 5–7 | +0.4 |
| ModelNet10 | quadrature | 0.916, 0.924 / 0.18, 0.21 | 0.47 / 0.30–0.33 | 110–119 | −3.1 |
| ModelNet10 | smoothed | 0.917, 0.921 / 0.20 | 0.46 / 0.77 | 118–123 | +0.50 |
| ModelNet10 | square | **0.933, 0.933** / 0.19, 0.20 | 0.70–0.72 / same | 9–10 | +0.05 |
| ModelNet10, SO(3)-augmented | grid | 0.790, 0.774 / 0.78 | 0.84–0.89 / same | 2 | +0.6 |
| ModelNet10, SO(3)-augmented | quadrature | 0.774, 0.773 / 0.78 | 0.70–0.71 / same | 12–14 | −0.05 |
| ModelNet10, SO(3)-augmented | smoothed | 0.761, 0.759 / 0.76 | 0.62–0.63 / 0.84–0.85 | 31–32 | +0.6 |
| ModelNet10, SO(3)-augmented | square | **0.797, 0.778** / 0.77 | 0.72–0.75 / same | 4–4.5 | +0.1 |
| chiral | quadrature | 0.661, 0.631 | 0.47–0.49 / 0.30–0.32 | 119 | −3.6 |
| chiral | smoothed | 0.819, 0.887 | 0.44, 0.63 / 0.74, 0.88 | 154, 37 | +0.5 |
| chiral | square | 0.676, 0.564 | 0.67–0.68 / same | 12–13 | 0.00 |
| ModelNet40 | grid | 0.868 / 0.14 | 0.54 / same | 22 | −0.4 |
| ModelNet40 | quadrature | 0.875 / 0.12 | 0.25 / −0.29 | 337 | −9.4 |
| ModelNet40 | smoothed | 0.876 / 0.14 | 0.24 / 0.66 | 361 | +0.25 |
| ModelNet40 | square | **0.880** / 0.12 | 0.47 / same | 21 | −0.00 |
| ShapeNet (mIoU) | grid | 0.725 / 0.30 | 0.63 / same | 17 | +0.05 |
| ShapeNet (mIoU) | quadrature | 0.750 / 0.31 | 0.10 / −2.66 | 13 375 | −30 |
| ShapeNet (mIoU) | smoothed | 0.743 / 0.30 | 0.10 / 0.30 | 13 445 | −0.54 |
| ShapeNet (mIoU) | square | 0.739 / 0.30 | 0.44 / same | 25 | −0.00 |
| QM9 (MAE meV) | grid | 190 / 240 | 0.89 / same | 3.8 | +0.59 |
| QM9 (MAE meV) | quadrature | 277 / 336 | 0.83 / 0.48 | 1995 | −3.8 |
| QM9 (MAE meV) | smoothed | 245 / 288 | 0.75 / 0.88 | 2269 | +0.06 |
| QM9 (MAE meV) | square | **189** / 248 | 0.75 / same | 5.5 | −0.00 |

- **`quadrature` makes things worse.** With an exact projection, the exact density runs away
  (λ(e) 100–340; QM9 about 2000; ShapeNet over 13 000) and λ_eff turns strongly negative
  (ShapeNet −30). It costs accuracy on chiral (0.63–0.66) and QM9 (277 meV).
  - *Why:* the layer only sees `L_out`-band coefficients, so the logits can sharpen λ beyond
    the band limit without changing the layer, and the KL penalty on the exact density does
    not hold this back.
  - *Why `grid` didn't do this:* the coarse grid of `grid` cannot resolve such sharpening, so
    its aliasing acted as an accidental regulariser.
- **`smoothed` makes λ_eff a density (positive, mass 1), but the exact density runs away just
  the same.** It is then uninterpretable: anything sharper than the kernel looks the same to
  the layer. It also costs accuracy on QM9 (245 meV) and augmented ModelNet10.
- **`square` is the only mode in which the learnt likelihood is exactly what the layer uses,**
  so nothing can run away. It matches or beats `grid` on ModelNet10 (0.933, both seeds),
  augmented ModelNet10, ModelNet40, ShapeNet and QM9 (189 meV), with:
  - a moderate λ (λ(e) 4–25);
  - no negative values;
  - no preferred axis (0.34–0.43), also on augmented data.

  It breaks equivariance somewhat more than `grid` with warm-up (ModelNet10 eq(rot 90°)
  0.70–0.72 against 0.82–0.85; augmented 0.72–0.75 against 0.84–0.89).
- **Exception: chiral.** With `square`, chiral overfits in both seeds (train loss 0.004–0.006,
  test 0.56–0.68), and `quadrature` does too (0.63–0.66), while `grid` with the same warm-up
  reaches 0.89 / 0.87 (eq(rot 90°) 0.86–0.90).
  - *Functional check (GPU):* the share of the logits' variance that depends on the cloud's
    orientation is 0.61 / 0.77 for `square` and 0.69 for `quadrature`, against 0.14 / 0.24 for
    `grid` and 0.15 / 0.35 for `smoothed`.
  - *Why it matters:* chiral's label is rotation invariant and every cloud is randomly
    oriented, so with only 4000 training clouds a network that relies on orientation-specific
    features memorises instead of learning handedness.
  - *Why `square` gets there:* it, and `quadrature`, deliver a sharper λ to the layers (λ(e)
    12–13 and about 119, against 3–6 for `grid`). The coarse grid of `grid` cannot resolve
    sharpening and its truncated fit damps the peak: an accidental brake on concentration,
    which `smoothed` provides by design.
  - *Conclusion:* `square` is not wrong. It removes an implicit regulariser that this task
    happened to need. On small data with a rotation-invariant label it needs explicit
    regularisation (a higher KL weight, a longer warm-up, or a prior that penalises rotation
    breaking more than reflection breaking).

### Sum of squares and 2D groups

Two extensions of `square`:
- **`sos` (SO(3)/O(3), also SO(2)/O(2)): λ ∝ f² + Σ_k g_k²**, with `SOS_COMPONENTS = 3`
  functions in total.
  - *Why:* on SO(3) a single square cannot represent every non-negative band-limited density.
    The reflection-only breaking λ = 1 + c·det(g) that chiral needs is reachable only through
    f = a + b·det. A sum of squares covers more.
  - *Parameters:* the extra functions are the parameter `QuadratureNormalisation.extra`, which
    marks the irrep map dirty like `fts_in`. They start at 1e-3 scale, since exactly zero would
    have zero gradient; λ is uniform to about 3e-5 at initialisation.
- **2D groups.** `quadrature`, `square` and `sos` now also apply to SO(2)/O(2)
  (`smoothed` stays 3D only).
  - *The problem in 2D:* the regular grid of 2·`L_out`+1 points keeps the mass exact, but the
    softmax still aliases and rings negative for peaked likelihoods (about −0.5 … −1 at a peak
    of 5–8× uniform, TV 0.12–0.28 to the exact density, in a direct SO(2) computation).
  - *Why `square` suits 2D:* on SO(2), by the Fejér–Riesz theorem, every non-negative
    trigonometric polynomial of degree 2L is |f|² for some f of degree L, so `square` covers
    exactly the non-negative densities the layer can use.
  - *CLI:* `--likelihood` in `medical_mnist2d.py` (2D and 3D MedMNIST); `sos` in all three
    training scripts.

*Two bugs in the first `sos` runs (both fixed; invalid runs kept in `runs/superseded/`):*
1. *Warm-up and decay left the extra functions free.* `--eq_warmup` and `--eq_wd` acted only on
   `fts_in`, so the g_k trained during the warm-up while f stayed fixed.
   `util.likelihood_params` now collects all likelihood parameters for `drop_eq_grads` and
   `make_optimizer`.
2. *Basis elements switched off at construction (the decisive one).*
   - *Cause:* the g_k started at small random values (1e-3), so λ was almost but not exactly
     uniform when the layer was built. `SingleBlockBasisSampler.normalize()` measures each
     basis element's norm with the λ of that moment. Norms that are exactly zero (elements that
     depend only on non-trivial coefficients, at a uniform λ) are left at scale 1, but tiny
     non-zero norms (below 0.1) mark the element degenerate and set its scale to 0 for good.
   - *Effect:* 237 of 243 elements of a test layer were switched off; the layer's filter no
     longer depended on λ, so the network stayed exactly equivariant. Accuracy matched fixed
     equivariance or was lower (ModelNet10 0.74–0.78, ModelNet40 0.49–0.56, chiral at chance),
     and aligned and rotated accuracy were identical.
   - *Fix:* the g_k now start as constants (`sos_init` = 0.3). λ ∝ 1 + Σ c² is then exactly
     uniform, and the gradient with respect to g_k's non-constant coefficients (2 g_k Y) is not
     zero.
   - *Lesson for any new likelihood parameterisation:* it must start **exactly** uniform. Test 9
     of `test_likelihood.py` now checks, for every mode, that no basis element is switched off
     and that a non-uniform λ changes the filter.

Tests 7 (`square` on SO(2)/O(2): exact to 3e-7, non-negative, uniform at initialisation) and 8
(`sos`: near-uniform at initialisation, non-negative, gradients reach the extra functions) of
`test_likelihood.py` pass.

*2D runs and implicit kernels:*
- *What happened:* the first 2D MedMNIST runs used implicit kernels (an MLP over coordinates)
  by accident, because `SteerableCNN.from_group` defaulted to `implicit=True`. With them the
  fixed O(2) network's output did not depend on its input, so it never trained (OrganAMNIST
  test accuracy 0.10, PathMNIST 0.18). The learnable networks trained (OrganAMNIST 0.78–0.80)
  but are not comparable to the paper's setup.
- *Fix:* the default is now `implicit=False` (the analytic basis, as the constructor already
  had). `double_mnist.py` passes the flag explicitly.
- *Records:* the runs are in `runs/superseded/implicit_2d/`, and the 2D comparison was repeated.

**Results: `sos`** (3D, `-L 2 -L_out 4`, warm-up; with the corrected initialisation):

| task | grid | square | sos |
|---|---|---|---|
| ModelNet10 | 0.923, 0.928 | 0.933, 0.933 | 0.923, 0.914 |
| ModelNet10, SO(3)-augmented (rotated test) | 0.78, 0.79 | 0.77, 0.77 | 0.73, 0.79 |
| chiral | 0.891, 0.874 | 0.676, 0.564 | 0.930, 0.580 |
| ModelNet40 | 0.868 | 0.880 | 0.872 |
| ShapeNet (mIoU) | 0.725 | 0.739 | 0.735 |
| QM9 (MAE meV) | 190 / 240 | 189 / 248 | 307 / 347 |

- *No consistent gain over `square`:* `sos` matches it on ModelNet10, ModelNet40 and ShapeNet,
  and varies more between seeds.
- *Clearly worse on QM9:* MAE 307 meV aligned (347 rotated) against 189–190 for `grid` /
  `square`, worse even than fixed O(3) (213). Its training loss is higher too (0.266 against
  0.18), so the extra freedom hurts optimisation.
- *Chiral:* seed 0 is the best result of all modes (0.930), but seed 1 overfits like `square`
  (train loss 0.008, test 0.58). So the extra squares do not reliably make the reflection-only
  breaking reachable.
- *Unneeded breaking returns:* on SO(3)-augmented data λ breaks more than with `grid` or
  `square` (min eq(rot 90°) 0.32 / 0.65 against 0.72–0.89).
- *Preferred axis returns:* some runs pick an axis again (largest axis eigenvalue 0.54–0.66;
  `square` 0.34–0.43).
- *Recommendation:* `square` stays the recommended interpretable parameterisation.

**Results: 2D MedMNIST, O(2)** (analytic basis, `-L 2 -L_out 4`, no warm-up since
`medical_mnist2d.py` has no such option; 25 epochs; test accuracy at the best validation
accuracy; two seeds):

| dataset | fixed O(2) | learnable, grid | learnable, square |
|---|---|---|---|
| OrganAMNIST (left / right organs) | 0.659 | 0.815, 0.820 | 0.809, 0.814 |
| PathMNIST (rotation-invariant tissue) | **0.826** | 0.816, 0.797 | 0.814, 0.798 |

- *OrganAMNIST: learnable is 15–16 points better than fixed.* The early layers stay
  near-equivariant (eq ≥ 0.98); the deeper ones relax (eq(rot 90°) about 0.74–0.77, λ(e) up to
  2.7). Reflections break a little more (reflection mass 0.42–0.43), as left / right organs
  require.
- *PathMNIST: fixed is best, yet λ breaks reflections strongly.* Mirror eq goes down to
  0.33–0.57 and the reflection mass to 0.16–0.30, at slightly lower accuracy. This is the same
  unneeded breaking as on SO(3)-augmented ModelNet; a warm-up, which helped there, is not
  available in this script.
- *`grid` and `square` agree in 2D (accuracy and λ):* λ stays mild (λ(e) ≤ 3.5), so even
  `grid`'s used likelihood stays clearly positive (minimum ≥ 0.24). The truncation problem of
  peaked 3D likelihoods does not arise at these concentrations.

Analysis: `sweep_analysis.py` (likelihood section) and `analyse_2d.py` in the analysis
directory (`/gpfs/work3/1/hpmlprjs/partial_escnn/analysis`). Its report embeds these tables.
See its README ("How the analysis runs, and what to keep in mind") for the pipeline and its
limits:
- which λ is analysed;
- Monte Carlo error;
- the functional check covers only the synthetic tasks and ModelNet;
- the report's sphere plots and viewer cover only the first round.

---

## 14. Breaking equivariance only partly: rotations about one axis

Can the learnt likelihood keep the rotations about one axis and break the others? The ideal
λ is uniform on the subgroup SO(2)_z and suppressed elsewhere. Two tasks have that answer:
- **ModelNet10 / 40 with rotations about z only** (`--rot_train z --rot_test z,so3`): the
  objects are upright, so rotating about the vertical axis keeps the label, and tilting does
  not.
- **`synthetic_tilt`** (`data/synthetic_points.py`): the label is the rod's elevation above the
  xy-plane (0 / 45 / 90°) with a uniformly random azimuth. It is invariant to rotations about
  z (and to mirror planes containing z) by construction.

**Runs:** learnable O(3) with the recommended setup (`-L 2 -L_out 4 --eq_warmup 10`) with `grid`
and with `square`, plus two fixed references: O(3), and the new `-g SO2z` (`rot2dOnR3`,
rotations about z only: the ideal fixed architecture).

**Correction (2026-10-21).** These runs predate the Fourier-convention fix (section 15): their
layers used λ_layer(g) = Σ_ψ √d_ψ [ψ-part of λ](g⁻¹), not the normalised λ. The λ tables below
are recomputed for λ_layer (`analyse.layer_coeffs`). The inversion matters for elements about
a fixed axis, the √d scaling makes λ_layer about twice as peaked: rotations about z are kept
much better than rotations about x / y (ModelNet10, grid: eq(z 90°) 0.94–0.95 against 0.63–0.65;
first reported, from λ, as 0.88–0.89 against 0.84–0.86).

**Analysis:** `analyse.axis_profile` and the last section of `sweep_analysis.py`:
- eq(h) for rotations about z and about x / y;
- eq(h) for the mirrors containing z and the xy-plane mirror;
- the preferred rotation axis (largest eigenvalue of the axis second moment, and |its
  direction · z|; both near 1 means rotations about z are kept).

**Other changes:**
- the point networks type the surface normals with the gspace's action on R³
  (`basespace_action`), which `SO2z` needs and which is unchanged for O(3);
- `--rot_test` takes a comma-separated list.

**Results** (test accuracy on aligned / z-rotated / SO(3)-rotated clouds; λ: least equivariant
layer; axis: largest eigenvalue of the axis second moment and |its direction · z|):

| task | fixed O(3) | fixed SO2z (ideal) | learnable, grid | learnable, square |
|---|---|---|---|---|
| ModelNet10, z-training | 0.74 / 0.74 / 0.76 | 0.88 / 0.90 / 0.19 | 0.88–0.90 / 0.89–0.90 / 0.21–0.23 | 0.87–0.90 / 0.89–0.91 / 0.19–0.24 |
| ModelNet40, z-training | 0.68 / 0.68 / 0.68 | 0.85 / 0.85 / 0.14 | 0.84 / 0.83 / 0.16 | 0.84 / 0.84 / 0.16 |
| synthetic tilt | 0.31 / – / 0.31 | 0.99 / – / 0.32 | 0.99 / – / 0.32 | 0.99 / – / 0.31–0.33 |

| λ (min over layers) | eq(z 90°) | eq(x/y 90°) | eq(mirror ∋ z) | eq(mirror ⟂ z) | axis eigenvalue | \|axis · z\| |
|---|---|---|---|---|---|---|
| ModelNet10, grid | 0.94–0.95 | 0.63–0.65 | 0.68–0.71 | 0.67–0.69 | 0.41 | 0.98 |
| ModelNet10, square | 0.62 | 0.23–0.28 | 0.23–0.31 | 0.20–0.27 | 0.43–0.44 | 0.99 |
| ModelNet40, grid | < 0 | < 0 | < 0 | < 0 | 0.69 | 0.62 |
| ModelNet40, square | < 0 | < 0 | < 0 | < 0 | 0.62 | 0.63 |
| tilt, grid | 0.83 | 0.62–0.63 | 0.61–0.75 | 0.61 | 0.43–0.49 | 0.93–0.99 |
| tilt, square | 0.52–0.53 | 0.29–0.34 | 0.24–0.32 | 0.23–0.27 | 0.43–0.44 | 0.96–0.98 |

(λ_layer is signed. ModelNet40's is so peaked and negative that 1 − TV of the signed
difference drops below 0.)

- **As a function, the learnable network finds the right symmetry.** It matches the ideal fixed
  SO2z network on every task: robust to rotations about z, failing under tilts (SO(3) test at
  the SO2z level), and far above fixed O(3), which cannot use the upright orientation.
- **λ gets the direction right, and partly the shape.**
  - *Direction:* on ModelNet10 and the tilt task the preferred rotation axis is z in every seed
    and both normalisations (|axis · z| 0.93–0.99). Unlike the arbitrary axis on SO(3)-augmented
    data, this axis means something.
  - *Shape:* rotations about z are kept much better than rotations about x / y (ModelNet10:
    grid 0.94–0.95 against 0.63–0.65; square 0.62 against 0.23–0.28). The axis eigenvalue
    stays low (0.41–0.49; it weights all large rotations, and a λ invariant under rotations
    about z need not concentrate its mass on them).
  - *Mirrors:* the mirrors containing z are as broken as the xy-plane mirror, although the tilt
    task is symmetric under them.
  - *Why not exact:* λ (square, and grid on tilt) breaks the z rotations as well, only less,
    and the network then learns the z invariance from the rotated training data: the same
    unneeded breaking as on SO(3)-augmented data, limited here but not removed by the warm-up.
- **Functional check: invariant to rotations about z, as intended.**

  | model | accuracy aligned / z-rot / SO(3)-rot | orientation share of the logits: SO(3) / about z | feature error, rotations about z (first → last layer) |
  |---|---|---|---|
  | ModelNet10, fixed O(3) | 0.69 / 0.69 / 0.69 | 0 / 0 | 0 |
  | ModelNet10, fixed SO2z | 0.90 / 0.90 / 0.22 | 0.76 / 0 | 0 |
  | ModelNet10, learnable grid | 0.88–0.90 / 0.88–0.90 / 0.23–0.24 | 0.72–0.73 / 0.000–0.001 | 0.03–0.05 → 0.06–0.07 |
  | ModelNet10, learnable square | 0.88 / 0.88–0.89 / 0.23–0.24 | 0.72–0.75 / 0.005 | 0.16–0.20 → 0.32 |
  | ModelNet40, learnable grid / square | 0.85–0.86 / 0.84–0.85 / 0.21 | 0.59 / 0.02–0.03 | 2.7–3.0 → 0.62–0.65 |
  | tilt, fixed SO2z | 0.99 / 0.99 / 0.37 | 0.88 / 0 | 0 |
  | tilt, learnable grid / square | 0.99–1.00 / 1.00 / 0.34–0.37 | 0.86–0.88 / 0.004–0.010 | 0.20–0.47 → 0.40–0.62 |

  - *Under general rotations* 59–88% of the output variance depends on the orientation, like
    the ideal SO2z network.
  - *Under rotations about z* it is 0–3%, and z-rotated accuracy equals aligned accuracy. The
    network has the capacity to break only the rotations about one axis, and does.
  - *Where the invariance comes from depends on the case:*
    - with `grid` on ModelNet10 the features are already nearly equivariant to rotations about
      z (error 0.03–0.07), so λ's mild z preference does part of the work;
    - with `square`, on tilt and especially on ModelNet40, the features change more under
      rotations about z and the invariance is assembled further on, by the weights and the
      head, learnt from the rotated training data.
  - *Conclusion:* as a function the learnable network finds exactly the SO(2)_z symmetry. The
    learnt likelihood shows it clearly with grid on ModelNet10, partly elsewhere.
- **ModelNet40 breaks almost everything** (eq of λ_layer below 0, axis not aligned with z: 0.62–0.63)
  and still reaches the SO2z accuracy on z-rotated clouds: there the invariance comes from the
  weights, not from λ.
- **`square` relaxes more than `grid`** (as on the other tasks) with the same direction; both
  keep z rotations about 0.2–0.4 better than x / y rotations.

**Two regularisation tests** (kept separate; both `-L 2 -L_out 4 --eq_warmup 10`, two seeds;
"gap" = eq(z 90°) − eq(x/y 90°), min over layers; eq of λ_layer, as above):

*1. Stronger KL* (`--likelihood square`, `-kl` = `-kl_U` = 1 / 3 / 10, head batch norm on):

| | KL 1 | KL 3 | KL 10 |
|---|---|---|---|
| ModelNet10 z-trained: accuracy aligned / z-rot | 0.87–0.90 / 0.89–0.91 | 0.88–0.89 / 0.89 | 0.88–0.89 / 0.89 |
| eq(z 90°) / eq(x/y 90°) | 0.62 / 0.23–0.28 | 0.76 / 0.51 | 0.88–0.89 / 0.72–0.73 |
| gap / axis eigenvalue | +0.21–0.24 / 0.43–0.44 | +0.13–0.14 / 0.40 | +0.08 / 0.38–0.39 |
| tilt: accuracy / gap | 0.99 / +0.11–0.16 | 0.99 / +0.08 | 0.99 / +0.04 |

- *λ moves back towards uniform in every direction at once.* The pattern stays (preferred
  axis z, |axis · z| 0.95–1.00), only smaller.
- *No accuracy cost:* most of λ's deviation at KL 1 is not needed for the task, and the
  network reaches the same function from a λ much closer to uniform (the amplification of
  section 12).

*2. No head batch norm* (`--no_head_bn`, KL 1):

| ModelNet10 z-trained | with head BN | without |
|---|---|---|
| grid: accuracy aligned / z-rot | 0.88–0.90 / 0.89–0.90 | 0.83–0.85 / 0.85 |
| grid: eq(z 90°) / eq(x/y 90°) | 0.94–0.95 / 0.63–0.65 | −0.08–0.59 / −0.11–0.12 |
| grid: axis eigenvalue / \|axis · z\| | 0.41 / 0.98 | 0.54–0.64 / 0.78–0.96 |
| square: accuracy aligned / z-rot | 0.87–0.90 / 0.89–0.91 | 0.84–0.85 / 0.84–0.87 |
| square: eq(z 90°) / eq(x/y 90°) | 0.62 / 0.23–0.28 | 0.29–0.40 / −0.08–−0.01 |

- *Without the head's free gain, λ has to do more of the work on ModelNet10.* It breaks much
  more and concentrates more on one axis (eigenvalue up to 0.64; gap up to +0.29 in one grid
  seed).
- *But it gets messier:* rotations about z break too, the axis direction is less consistent
  (|axis · z| 0.76 in one seed), and accuracy drops about 4 points at a higher training loss
  (0.23–0.27 against 0.10).
- *Tilt is unaffected*, probably because the task is easy enough that the head's gain does not
  matter.

*Conclusion.*
- *Shape:* λ's shape is robust: rotations about z are clearly preferred (with grid on
  ModelNet10 almost exactly kept), but λ is not a clean subgroup.
- *Magnitude:* set by the regularisation and the network's gain.
- *What would help:* neither change rewards a λ that is constant along a subgroup. Section 16
  adds that as a configuration (`--eq_subgroup`), with a fixed or a learnt axis.
- **What would sharpen the subgroup structure:**
  - a stronger regulariser against breaking that the data does not need (KL weight, a longer
    warm-up);
  - a prior favouring λ that is constant along a subgroup;
  - *not* a larger `L` or `L_out` on its own. A layer only uses the components of λ for the
    irreps in its kernels' tensor products. With fields up to l = 1 (`act_L` 1) and filters up
    to frequency 2 (`--max_freq` 2) that is l ≤ 3: measured on the fused basis maps, the
    components l = 4–8 have exactly zero effect.
    - *This explains two earlier observations:* `L_out 4` helped over `L_out 2` (it adds
      l = 3), and `L_out 6` did not.
    - *Also:* the subgroup structure itself does not need a large `L`. Logits c·R_zz(g) (degree
      1) concentrate on the rotations about z as c grows.
    - *What would help:* higher field or filter frequencies (`act_L`, `--max_freq`), so the
      layers can use a sharper λ, at a higher cost.

## 15. The Fourier convention of the likelihood (fixed 2026-10-21)

### The bug

The likelihood is λ(g) = A(g) · f, with A the sampling matrix of `fouriernonliniearity._build_kernel`
/ `InvFourier` / `sampling_matrix_so3`. That code is copied from escnn's `FourierPointwise`, so
it uses escnn's Fourier convention, λ(g) = Σ_ψ √d_ψ tr(F_ψ ψ(g)), that is
F_ψ = √d_ψ ∫ λ(g) ψ(g)ᵀ dg. The normalisation (softmax / square), the KL, the alignment loss and
all analysis use this λ.

The Wigner-Eckart solution of the λ-averaged kernel needs λ̂(ψ) = ∫ λ(g) ψ(g) dg. The irrep
mapping, `IrrepsMapFourierBLact.get_fourier_transforms` / `forward`, handed the blocks F_ψ over as
they are (expanded with the endomorphism basis): no transpose, no 1/√d. So the layers integrated
against a different function,

  λ_layer(g) = Σ_ψ √d_ψ [ψ-part of λ](g⁻¹)     (SO(2): √2 λ(g), no inversion).

**Found** while adding the subgroup constraint: with a λ invariant under left translates by the
rotations about z the layers were not z-equivariant, with a right-invariant one they were. **Verified**
on the mapping matrices themselves: c^{jJ} = E_g[λ_layer(g) (j ⊗ J)(g)] CB (relative error 0.03 for
SO(3) / O(2), 0.06 for O(3), Monte Carlo; every other candidate ≥ 0.3). It has been in the code
since the initial commit (e27c5ef).

**Fix.** `get_fourier_transforms` now hands the solver ∫ λ(g) ψ(g) dg exactly:
`_fourier_block_maps` in `irreps_mapping.py` measures, per irrep, the linear map from λ's
coefficients to that block. λ's ψ-part is K vec(ψ(g)) for a constant K (least squares on random
elements; the relation is exact), and ∫ vec(ψ) vec(ψ)ᵀ dg is the projector onto ψ's commutant
(its endomorphism basis). This holds for every group type, including complex SO(2) irreps and
finite groups. It is the only version: the layers now use λ itself and are h-equivariant iff
λ(h⁻¹g) = λ(g). The fused maps are measured from this code and inherit the fix.

**Tests.**
- `benchmarks/test_fourier_convention.py`: c^{jJ} = E_g[λ (j ⊗ J)] CB for C8, D4, SO(2) and O(2)
  (exact sums, error 3e-8), and SO(3) and O(3) (Monte Carlo, error 0.02 / 0.04).
- `test_subgroup.py` (section 16).
- The existing suites pass: `test_fused_equivalence`, `test_likelihood`, `test_pointconv`,
  `test_network_equivalence`, `test_normalisation`.
- `test_numerics` goldens were regenerated from the fixed code (the old ones encode the old
  convention; a copy is in `analysis/debug/goldens_old_convention.pt`).
- `test_amp` now starts the GradScaler at 2¹⁰: the 3D net's `fts_in` gradients reach ~10, and
  times the default 2¹⁶ that overflows fp16 everywhere. GradScaler would skip that step; at 2⁸
  the gradients match fp32.

### Impact on the earlier results

Every run before the fix (sections 8 and 10–14, the MedMNIST runs, and the paper's code)
trained layers on λ_layer. Their accuracies and the functional checks are unaffected: they
measure the network. Statements about λ need reading as statements about the normalised λ,
which is not what the layers used.

- **Regulariser and normalisation.** The KL, the warm-up, the weight decay and the
  normalisation acted on λ. Squaring (`square`, `sos`) made λ non-negative, not λ_layer.
- **How much λ_layer differs** (min over layers, from `sweep_analysis.py`, whose tables now
  carry λ_layer columns "u"):

  | run | eq(rot 90°): λ → λ_layer | max λ(e): λ → λ_layer | min λ_layer |
  |---|---|---|---|
  | ModelNet10 aligned, grid, warm-up | 0.82–0.85 → 0.62–0.68 | 5.0–7.4 → 10.0–15.2 | −0.31 to −0.04 |
  | ModelNet10 aligned, square | 0.70–0.72 → 0.34–0.37 | 9.3–10.0 → 20.9–22.6 | −1.1 |
  | ModelNet10 SO(3)-augmented, grid, warm-up | 0.84–0.89 → 0.64–0.75 | 1.8–2.4 → 2.9–4.3 | +0.07 to +0.11 |
  | ModelNet10 SO(3)-augmented, no warm-up | 0.36–0.46 → < 0 | 16–25 → 33–53 | −9 to −4 |
  | chiral, grid | 0.86–0.90 → 0.70–0.77 | 2.9–5.8 → 5.4–11.8 | −0.01 to +0.19 |
  | QM9, grid, warm-up | 0.89 → 0.75 | 3.8 → 7.4 | +0.19 |
  | ModelNet40 / ShapeNet, all normalisations | 0.1–0.63 → mostly < 0.3, often < 0 | | down to −35 (ShapeNet `quadrature` −103) |
  | 2D MedMNIST (O(2): √2, inverted) | 0.67–0.99 → 0.53–0.99 | 1.0–3.2 → 1.0–3.9 | ≥ +0.22 |

  (eq of a signed λ_layer is 1 − TV of the signed difference, and goes below 0 when λ_layer is
  strongly negative.)
- **Consequences for the conclusions.**
  - *Amplification (section 12).* "λ is barely broken but the network is strongly
    non-equivariant" was partly this: the layers broke equivariance about twice as much as λ
    showed.
  - *Comparisons within a table hold.* The ordering of variants (weight decay, warm-up, KL
    weight, normalisation) is the same for λ and λ_layer.
  - *Fine structure is exaggerated.* λ_layer's high-l components are amplified (×√3 at l = 1,
    ×√5 at l = 2, ×√7 at l = 3), so the layers saw sharper, signed functions. The large-L runs
    (`L4Lo4`) and the peaked runs without warm-up have λ_layer far from any density.
  - *Axis-specific results (section 14).* Rotations about z were kept much better than λ
    showed (left versus right translates: the inversion); section 14's tables are recomputed
    for λ_layer.
  - *2D.* The scaling is only √2 (O(2) also inverted), so the 2D numbers move less (eq(rot 90°)
    down by up to 0.14).
- **Analysis of old runs.** `irreps_mapping.legacy_layer_coefficients` converts an old run's
  `fts_out` into the coefficients of its λ_layer (exact: f' = W⁺ vec(old block)).
  `analyse.layer_coeffs` / `layer_profile`, `analyse_2d.layer_coeffs`, the "u" columns of
  `sweep_analysis.py`, `axis_profile` and the report's viewer ("used by the layers") use it for
  runs whose saved likelihoods lack `fourier="fixed"`. `util.save_run_stats` writes that key
  from now on.
- **New runs.** Every run after the fix (section 16 onwards) uses the corrected convention.
  Runs started before it are in `runs/superseded/old_fourier_convention/`.

## 16. Making λ match what the network does: gain control, a subgroup constraint, self-calibration

Three ways to bring the learnt likelihood closer to the network's actual degree of equivariance,
tested separately. All runs use the fixed Fourier convention (section 15), `-g O3 --learn_eq -L 2
-L_out 4 --eq_warmup 10`, two seeds, and both `grid` and `square`. Tasks:
- `synthetic_tilt` (label invariant under the cylinder group of the z axis);
- `synthetic_orient_nuisance` (label invariant under D2h, the symmetries of the coordinate axes);
- `synthetic_chiral` (label invariant under SO(3), flipped by reflections);
- ModelNet10 trained with rotations about z (no exact ground truth).

Runs are `runs/cal_<task>_<likelihood>_<variant>_s<seed>`, submitted with
`experiments/slurm/train_many.sh` (four runs per GPU) from the lists in `analysis/lists/`.

### Yardstick (`analysis/full_runs/calibration.py`, `analysis/cal_summary.txt`)

For 64 fixed elements h of O(3): rotations by 30–180° about z, x, y and 12 random axes, 12
mirrors, and the inversion. Three profiles over these elements:
- e(h): the likelihoods' view, the product over layers of eq_l(h) (the λ the layers use).
- f(h): the network's, measured as 1 − TV between the predictive distributions on x and h·x,
  over 256 test clouds.
- g(h): the task's, the probability that h keeps the label, from the generator.

Metrics:
- shape: Pearson r(e, g), r(f, g), r(e, f);
- magnitude: mean |e − f| and the ratio (1 − mean e) / (1 − mean f), where 1 means λ deviates
  from equivariance exactly as much as the network does, and < 1 means λ understates it;
- gap: eq(z 90°) − eq(x/y 90°), for e and for f.

Values below are means over the two seeds, grid / square.

| variant | tilt r(e,g) | orient r(e,g) | chiral r(e,g) | ModelNet10-z r(e,f) | r(e,f) range | ratio range | accuracy |
|---|---|---|---|---|---|---|---|
| baseline (head BN) | 0.37 / 0.30 | 0.27 / 0.49 | 0.30 / 0.48 | 0.75 / 0.57 | 0.36–0.79 | 0.41–2.18 | chiral square 0.70 |
| head BN without scale/shift | 0.41 / 0.30 | 0.29 / 0.49 | 0.24 / 0.52 | 0.73 / 0.56 | 0.29–0.82 | 0.39–1.76 | = baseline |
| no head BN | 0.33 / 0.23 | 0.14 / 0.48 | 0.33 / 0.45 | 0.57 / 0.58 | 0.38–0.86 | 0.81–1.87 | ModelNet10 −7 pts, chiral −13 / −8 pts |
| spectral-norm head, no BN | 0.39 / 0.26 | 0.38 / 0.43 | 0.48 / 0.34 | 0.56 / 0.57 | 0.54–0.80 | 1.36–2.48 | ModelNet10 −24 pts, chiral −16 pts |
| subgroup, true axis | **0.92 / 0.92** | **0.85 / 0.82** | **1.00 / 1.00** | 0.75 / 0.71 | 0.71–1.00 | 0.14–1.09 | chiral 0.97 / 0.96; others = baseline |
| subgroup, learnt axis | 0.64 / 0.52 | 0.86 / 0.74 | – | 0.45 / 0.37 | 0.37–0.88 | 0.37–1.04 | tilt −1 pt, ModelNet10 −0.5 to −1 pt |
| calibration loss, weight 1 | 0.56 / 0.48 | 0.40 / 0.51 | 0.67 / 0.51 | 0.78 / 0.73 | 0.57–0.79 | 0.93–2.67 | chiral square 0.91 |
| calibration loss, weight 10 | **0.75 / 0.75** | 0.40 / 0.43 | **0.92 / 0.99** | **0.91 / 0.93** | **0.88–1.00** | **0.97–1.36** | chiral square 0.92; others = baseline |

Other accuracies: tilt 0.98–0.99, orient 1.00, ModelNet10-z 0.88–0.89 (z-rotated) for every
variant except those flagged. The network's own shape r(f, g) is 0.84–0.90 (tilt), 0.70–0.73
(orient) and 0.89–1.00 (chiral) at baseline; with the true subgroup it rises to 0.96–1.00.

**1. Gain control (`--head_norm`) does not calibrate λ.**
- *No effect:* `bn_noaffine` behaves exactly like batch norm. Removing the learnt scale is not
  what matters.
- *Without batch norm, or with a 1-Lipschitz (spectral) head:* λ breaks more (ratio up to 2.5,
  overshooting the network), but not in the right places (r(e, g) unchanged or lower), and
  accuracy drops (ModelNet10 −7 / −24 points, chiral −8 to −16).
- *Conclusion:* the head's gain changes how far λ moves, not where. It is not the reason λ's
  shape is wrong.

**2. A subgroup constraint (`--eq_subgroup`) gives the right shape, when the subgroup is known.**
- *Shape:* with the task's true subgroup and a fixed axis, λ has the task's shape (r(e, g)
  0.82–1.00).
- *Network:* the network's own invariance profile improves too (r(f, g) 0.96–1.00).
- *Accuracy* is unchanged, or better on chiral (square 0.70 → 0.96: square's chiral failure,
  section 13, disappears once λ cannot break rotations).
- *Magnitude:* λ understates the network's breaking (ratio 0.14–0.56 on tilt and chiral). λ
  only breaks within the allowed directions, and the network amplifies that (section 12).
- *ModelNet10-z (SO(2) about z):* no gain in r(e, f); λ was already z-preferring (section 14).
- *Learnt axis: does not work in this form.* The axes moved only 0–30° from their random
  initialisation in every run. On tilt and ModelNet10, λ then ends up invariant under a
  random-axis subgroup (gap ≈ 0). On orient the learnt-axis variant scored like the fixed one
  (r(e, g) 0.86 / 0.74), although its frames also stayed near their random start; why is
  unclear.
  - The axis gradient vanishes while λ is uniform, and by the time λ has structure it is
    adapted to the initial axis.
  - It is also 2.7× slower per epoch (the projector's matrix exponential is recomputed on
    every access to `fts_in`).
  - Possible fixes: initialise the axis from an unconstrained warm-up run's preferred axis,
    give it its own learning rate, or share one axis across layers.

**3. Self-calibration (`--calib`) makes λ describe the network, at 4× the training time.**
- *Fit:* with weight 10, λ's network-level profile matches the measured one (r(e, f)
  0.88–1.00, mean |e − f| 0.03–0.17, ratio 0.97–1.36), with no accuracy cost.
- *Square on chiral:* it is rescued as well (0.70 → 0.92).
- *Task shape:* because the network itself has roughly the right invariance, λ's agreement with
  the task follows (r(e, g) 0.75 on tilt, 0.92–0.99 on chiral). On orient it stays at
  0.40–0.43: there the network's own profile is only r(f, g) 0.66–0.70.
- *z preference:* the gap in λ rises to 0.47–0.64 (network 0.70–0.76), against 0.18–0.41
  without the loss.
- *Weight 1* is halfway.
- *Cost:* three extra forward passes per step (reference plus two random elements, eval mode),
  so 49 s instead of 12 s per epoch. It also changes what λ means: λ is then fitted to the
  network instead of being an independent description of it.

**Recommendation.**
- To make λ readable: use `--calib 10` when the extra training time is affordable.
- When the symmetry to keep is known: use `--eq_subgroup` with a fixed axis. It is free, and
  makes the remaining breaking exactly confined to it.
- Do not use head gain control.

**Code.**
- `irreps_mapping.SUBGROUP` / `SubgroupProjection` and `util.EQ_SUBGROUPS` /
  `configure_likelihood` (test `benchmarks/test_subgroup.py`).
- `networks_point.SteerablePointNet(head_norm=...)`.
- `util.get_calibration_loss`, `functional_agreement`, `lambda_equivariance` (checked against a
  direct translate computation).
- `analysis/full_runs/calibration.py`, `analysis/run_calibration.sh`.

### Follow-up: one learnt axis for the whole network (`--eq_axis shared`)

The per-layer learnt axis failed because each axis stayed near its random start. Sharing one
axis between all layers (`_SHARED_AXES`, keyed by network) gives it the gradient of every layer.
Same setup as above, grid and square, two seeds (`cal_<task>_<lik>_sg<sub>S_s<seed>`):

| task (subgroup) | fixed z axis: accuracy / r(e, g) | shared learnt axis: accuracy / r(e, g) | learnt axis: angle to z / to its start |
|---|---|---|---|
| tilt (cylinder) | 0.98 / 0.92 | **0.72** / 0.22 | 90° / 17–22° |
| orient (D2h) | 1.00 / 0.85 | 0.98–1.00 / 0.59–0.69 | 61–88° / 7–33° |
| ModelNet10-z (SO(2)) | 0.88 / gap_e +0.48 | **0.81–0.84** / gap_e −0.13 | 71–79° / 3–9° |

- The axis is shared as intended (identical in every layer), but it barely moves: 3–33° from a
  start 69–73° away from z. Sharing does not fix the weak axis gradient.
- On tilt it settles at exactly 90° from z, a local optimum: a horizontal axis keeps a few
  elements that are compatible with the elevation classes (the 180° rotation about it, the
  mirror ⟂ z), but not its rotations. The layers are then forced into a wrong symmetry and
  accuracy falls from 0.98 to 0.72.
- **A learnt subgroup axis is not usable by gradient descent from a random start**, per layer or
  shared. Use a fixed axis when the symmetry is known; learning it would need a search over
  candidate axes or an initialisation from the data's principal axis.

## 17. Nesting: a layer cannot use symmetry an earlier layer broke

Once layer l breaks an element h, its output no longer transforms under h, so h-equivariance of
layer l+1 buys no network-level equivariance; it only constrains the kernels. The meaningful
configuration is nested, Sym(λ_{l+1}) ⊆ Sym(λ_l), in the soft version eq_{l+1}(h) ≤ eq_l(h) for
every h. (The network as a whole can still become h-invariant after a broken layer, through what
the weights learn, but not through λ_{l+1}. With skip connections a regain can be legitimate.)

**The KL term does not enforce it.** It is KL(λ_l ‖ λ_{l−1}) with λ_{l−1} detached, the direction in
which narrowing is cheap and broadening expensive. But it constrains where λ_l puts mass, not its
symmetry, and band-limited softmax likelihoods have no zeros, so broadening is cheap too. Through
Pinsker it bounds |eq_l(h) − eq_{l−1}(h)| ≤ 2√(KL/2), in both directions alike.

**Check** (`analysis/full_runs/nesting.py`, `analysis/nesting.txt`): per run, over consecutive
layers and 64 elements (35 for O(2)), D = eq_{l+1}(h) − eq_l(h) of the likelihood the layers use.
`viol` = Σ max(0, D) / Σ |D| (0 = nested), `max+` = the largest regain. Over ~340 learnt runs the
median `viol` is 0.00–0.07 per family, but a regain above 0.05 occurs in 61% of ModelNet10-z runs,
41% of ModelNet10, 38% of MedMNIST2D, 17–27% of the synthetic calibration tasks, and 17% of Double
MNIST (which has the strongest KL weight, 3). Regains sit mostly in the last layer pair, at 180°
rotations, mirrors and the inversion; they are largest where λ can drift (warm-up, augmentation).

**The nesting loss** (`--nest W`, `util.get_nesting_loss`): for k random elements per step
(`--nest_k`, default 4), mean over layer pairs of mean_h max(0, eq_l(h) − sg[eq_{l−1}(h)]).
Breaking more is free; the gradient reaches the later layer only. Layers pair by `layer_id` as in
`get_kl_loss`. O(3)/SO(3).
- *Cost.* Computing the translation matrices ρ(h) on the CPU for every layer and step made
  training 2.4× slower (12.5 vs 5.1 s per epoch). Now they are computed once per band limit, and
  `--nest` draws its elements from a fixed bank of 256 (`util.ElementBank`) whose matrices stay on
  the GPU (~110 MB): 5.6 vs 5.2 s per epoch on an A100. `lambda_equivariance` (`--calib`) shares
  the per-band computation.
- *The hinge alone has a trivial minimum* (break everything). With Adam and nothing pulling back,
  a later layer overshoots to eq ≈ −1.6 in the toy test; with an opposing force (task, KL) it
  stops at the boundary. Watch for over-breaking if the KL is removed and `--nest` is large.

**Results** (`-g O3 --learn_eq -L 2 -L_out 4 --eq_warmup 10`, grid, two seeds; yardstick of
section 16):

| run | viol | max+ | accuracy | ratio | mean \|e − f\| |
|---|---|---|---|---|---|
| ModelNet10 aligned, baseline | 0.27–0.32 | +0.04 | 0.92 | 0.66 | 0.23 |
| … `--nest 1` | 0.01–0.02 | +0.012–0.018 | 0.92 | 0.72 | 0.20 |
| … `--nest 10` | 0.00 | +0.007 | 0.91 | 0.73 | 0.20 |
| ModelNet10-z, baseline | 0.35–0.46 | +0.05–0.08 | 0.88 | 0.68 | 0.26 |
| … `--nest 1` | 0.02 | +0.013–0.029 | 0.87 | 0.75 | 0.23 |
| … `--nest 10` | 0.00 | +0.001–0.003 | 0.87 | 0.74 | 0.23 |
| … `--nest 10 -kl 0` | 0.00–0.01 | +0.006–0.012 | 0.87 | **0.89** | **0.20** |

- The regains disappear, at no accuracy cost (last-5-epoch means within ±0.005; the
  best-epoch accuracy of ModelNet10-z is about 1 point lower).
- The last layer breaks a bit more (eq 0.88–0.89 → 0.82–0.86): later layers can only keep what
  earlier ones kept.
- Calibration improves somewhat: λ understated the network's breaking (ratio 0.66–0.68), less so
  with nesting (0.72–0.75), and with nesting instead of the inter-layer KL 0.89. The shape match
  r(e, f) ≈ 0.75 and the z-vs-x/y gap are unchanged.
- Nesting does **not** replace the inter-layer KL. With `-kl 0` ModelNet10-z looked best (ratio
  0.89), but in the full recipe (below) aligned ModelNet10 ran away: the hinge allows unlimited
  breaking, `-kl_U` restrains only the first layer, and the last layer's λ became so peaked that its
  band-limited version rings negative (eq −0.17 to −0.63; r(e, f) 0.11).

**The full recipe** (`--nest 10 --pd -align 0 -kl_U 1`, three seeds, `cal_<mn10|mn10z>_grid_rec_kl<1|0>`):

| family | variant | accuracy best / last-5 | last layer eq | viol | r(e, f) | mean \|e − f\| | ratio | gap_e |
|---|---|---|---|---|---|---|---|---|
| ModelNet10 | baseline (5 seeds) | 0.925 / 0.915 | 0.88 | 0.27–0.32 | 0.74 | 0.23 | 0.66 | – |
| | recipe, `-kl 1` | 0.924 / 0.912 | 0.79–0.83 | 0.00 | 0.71 | 0.18 | 0.78 | – |
| | recipe, `-kl 0` | 0.928 / 0.918 | −0.17 to −0.63 | 0.00 | 0.11 | 0.46 | 1.74 | – |
| ModelNet10-z | baseline (5 seeds) | 0.894 / 0.883 | 0.89 | 0.35–0.46 | 0.75 | 0.26 | 0.68 | 0.41 |
| | recipe, `-kl 1` | 0.892 / 0.885 | 0.76–0.84 | 0.02–0.08 | 0.66 | 0.20 | 0.88 | 0.41 |
| | recipe, `-kl 0` | 0.896 / 0.884 | 0.73–0.77 | 0.01–0.03 | 0.67 | 0.17 | 1.03 | 0.41 |

Accuracy equal throughout (`-kl 0` vs `-kl 1`: paired p 0.17–0.48). With `-kl 1` the layers are
nested, λ is closer to the network than at baseline, and the z preference that `--pd` alone weakened
(gap 0.25–0.28, §18) is back at 0.41.

Test: `benchmarks/test_nesting.py` (eq = 1 for uniform λ; the loss is 0 when later layers break
more and positive for a regain; gradient to the later layer only; the element bank gives the same
eq as the elements themselves; with a pull towards uniform the later layer regains 0.40–0.46
without the loss and ≤ 0.03 with it, staying at the boundary).

## 18. Where λ's mode sits: the alignment loss as gauge fixing, and positive-definite likelihoods

**Why the alignment loss is needed.** With the fixed convention a layer's mapping is
c = E_g[λ(g) (j⊗J)(g)]·CB. A translated likelihood λ'(g) = λ(g₀⁻¹g) gives c' = (j⊗J)(g₀)·c, which
through the Clebsch–Gordan equivariance conjugates the kernel: the layer becomes g₀ ∘ layer ∘ g₀⁻¹.
If every λ is translated by the same g₀ the network telescopes (non-linearities and batch norms are
equivariant) to N' = g₀ ∘ N ∘ g₀⁻¹, the same network in a rotated input frame. So:
- the task cannot pin the mode: with rotation-augmented data it is exactly indifferent to g₀, and
  otherwise only the input frame changes;
- reading λ needs e as the reference: with a shifted mode eq(h) becomes eq(g₀⁻¹hg₀);
- the regularisers between layers (KL, nesting) compare likelihoods in one frame; layers with
  different modes break that.
The alignment loss fixes this gauge softly (λ(e) pushed to the maximum).

**Confirmed in training.** ModelNet10 trained SO(3)-augmented (`--rot_train so3`, the exact gauge
case), without the alignment loss (`-align 0`): λ's mode drifts to 0.95–1.63 (offset of the maximum
from λ(e), relative to max − mean) in both seeds, against 0.00–0.08 with it.

**Positive-definite likelihoods.** A function f(g) = Σ_ψ d_ψ tr(F_ψ ψ(g)) with every block F_ψ
symmetric PSD is positive definite (Bochner). Then f(g) ≤ f(e) (the gauge fixed exactly),
f(g⁻¹) = f(g) (harmless: eq(h) = eq(h⁻¹) anyway), and Krein's inequality
|f(h⁻¹g) − f(g)|² ≤ 2 f(e)(f(e) − f(h)) holds: a value near the peak at h means the layer is nearly
h-equivariant. The plain parametrisation allows a bump at h without h-invariance; this one does not.
exp and squares of positive-definite functions are positive definite, so the likelihood the layer
uses is too (exactly for `square`; up to the grid fit for the softmax normalisations).

**How positive definite are learnt likelihoods?** (`analysis/full_runs/pd_check.py`,
`analysis/pd_check.txt`: the share of each layer's Fourier energy outside the PSD cone, and the mode
offset.) For grid and square the likelihood the layers use is close to positive definite (median
share 0.000–0.026, 90th percentile ≤ 0.07) and its mode is at e in 90–100% of runs. The exceptions
are the SO(3)-augmented ModelNet runs (pre-fix; mode 0.07–0.28 off, regains up to 1.5), peaked
QM9/ModelNet40 runs, and the prototype normalisations (sos, quadrature, smoothed: up to 0.47).
Correlation with the regains of section 17: Spearman ρ 0.23–0.31; with calibration weak.

**Implementation (`--pd`, `irreps_mapping.POSITIVE_DEFINITE`, `PSDProjection`).** `fts_in` stays a
free parameter; at every refresh (once after each update, before use) each block M = ∫fψ (the exact
block maps of `_fourier_block_maps`) is replaced by its nearest symmetric PSD matrix and mapped
back. For grid / quadrature / smoothed the logits are constrained (nontrivial irreps; the softmax
ignores the constant), for square f itself. Uniform λ is in the cone, so training starts exactly
equivariant. Not with `sos` or `--eq_subgroup`.
- *A first version factorised the blocks as B Bᵀ and failed:* at the uniform start B = 0 is a
  saddle (the gradient vanishes with B); blocks that shrank once never regrew under Adam, so almost
  every block collapsed to 0, the likelihoods stayed near uniform (eq 0.96–0.97) and the networks
  behaved as if fully O(3)-equivariant (aligned ModelNet10 0.92 → 0.76). The unconstrained runs show
  that nearly positive-definite λ work, so this was optimisation, not representation. Those runs are
  in `runs/superseded/pd_factorised/`.
- *Limit of the projection:* from uniform it fits positive-definite targets up to max/mean ≈ 20
  (learnt likelihoods: 1.1–3) exactly; an extreme target (max/mean 244) stalls at 0.04–0.09 relative
  error, as does a straight-through variant, while an unconstrained parameter reaches 1e-4.

Test: `benchmarks/test_positive_definite.py` (O(3), SO(3), O(2), SO(2) with complex-type irreps;
grid and square: projected blocks symmetric PSD, projection idempotent, maximum at e and Krein's
inequality, λ_layer's maximum at e, exactly uniform start, gradients, fitting a non-uniform
positive-definite target from uniform, and a trained `R3PointConv` keeping every mode at e).

**Results** (projection; `-g O3 --learn_eq -L 2 -L_out 4 --eq_warmup 10`, grid, two seeds; `-align 0`
switches the alignment loss off; λ = what the layers use, yardstick of section 16):

| run | accuracy | PD share / mode offset | mean e (λ) | mean f (network) | r(e, f) | mean \|e − f\| | ratio | gap_e |
|---|---|---|---|---|---|---|---|---|
| ModelNet10 aligned, baseline | 0.92 | 0.004–0.006 / 0.00 | 0.62 | 0.42 | 0.74 | 0.23 | 0.66 | 0.02 |
| … `--pd` | 0.92 | 0 / 0 | 0.56 | 0.42 | 0.69 | 0.19 | 0.76 | 0.02 |
| … `--pd -align 0` | 0.92 | 0 / 0 | 0.58 | 0.42 | 0.72 | 0.20 | 0.72 | −0.01 |
| ModelNet10-z, baseline | 0.88 | 0.010–0.014 / 0.00 | 0.62 | 0.44 | 0.75 | 0.26 | 0.68 | 0.41 |
| … `--pd` | 0.88 | 0 / 0 | 0.54 | 0.46 | 0.62 | 0.23 | 0.86 | 0.28 |
| … `--pd -align 0` | 0.87 | 0 / 0 | 0.47 | 0.45 | 0.56 | 0.22 | 0.98 | 0.25 |
| ModelNet10 SO(3)-augmented, baseline | 0.72 | 0.001–0.022 / 0.00–0.08 | 0.71 | 0.94 | 0.65 | 0.23 | 4.9 | 0.00 |
| … `-align 0` | 0.72 | 0.001 / **0.95–1.63** | 0.90 | 0.99 | 0.91 | 0.08 | 6.5 | −0.01 |
| … `--pd` | 0.73 | 0 / 0 | 0.76 | 0.94 | 0.71 | 0.18 | 4.2 | 0.00 |
| … `--pd -align 0` | 0.72 | 0 / 0 | **0.94** | 0.99 | **0.90** | **0.05** | 5.2 | −0.01 |

(Accuracy: on aligned / z-rotated / SO(3)-rotated test clouds respectively. On SO(3)-augmented data
the network is almost invariant, 1 − mean f ≈ 0.01–0.06, so the ratio is not meaningful there; read
mean e against mean f.)
- **`--pd` works:** the likelihoods are exactly positive definite with the mode at the identity in
  every run, at about the baseline's accuracy (aligned 0.91–0.92, z 0.88, SO(3)-augmented 0.75–0.77
  on rotated clouds). A five-seed check (seeds 0–4) of `--pd -align 0` against the baseline:

  | | best epoch: baseline / `--pd -align 0` | last-5 mean: baseline / `--pd -align 0` | paired p |
  |---|---|---|---|
  | ModelNet10 aligned | 0.9247 ± 0.0029 / 0.9262 ± 0.0037 | 0.9145 ± 0.0041 / 0.9161 ± 0.0035 | 0.28 / 0.59 |
  | ModelNet10-z (z test) | 0.8938 ± 0.0013 / 0.8934 ± 0.0026 | 0.8832 ± 0.0042 / 0.8845 ± 0.0036 | 0.81 / 0.62 |

  Differences −0.04 to +0.15 points, per-seed differences within ±1 point either way: no cost.
- **It replaces the alignment loss:** without it and without `--pd` the mode drifts on
  SO(3)-augmented data (0.95–1.63); with `--pd -align 0` it stays at the identity, at the same
  accuracy.
- **The alignment loss itself causes unneeded breaking on SO(3)-augmented data.** The network is
  almost exactly invariant there (mean f 0.94–0.99), but with the alignment loss λ breaks a lot
  (mean e 0.71, 0.76 with `--pd`): pushing λ(e) to the top of the grid sharpens the peak at the
  identity. Without it λ stays near uniform and matches the network (`--pd -align 0`: mean e 0.94,
  |e − f| 0.05, r(e, f) 0.90). Part of what section 12 attributed to optimisation (λ breaking
  symmetry the data does not single out) is therefore the alignment loss.
- On aligned ModelNet10 `--pd` changes little (ratio 0.66 → 0.72–0.76). On ModelNet10-z the ratio
  gets close to 1 (0.86–0.98), but λ's shape fits the network less (r(e, f) 0.75 → 0.56–0.62) and
  its z preference weakens (gap 0.41 → 0.25–0.28); seed 0 broke more in its first layer in both
  variants.
- `--pd` does not make the layers nested (regains up to +0.28 on ModelNet10-z); combine it with
  `--nest` for that.

**Recommendation:** use `--pd -align 0` instead of the alignment loss: it fixes the mode exactly and
avoids the alignment loss's unneeded breaking on rotation-augmented data, at no accuracy cost.

## 19. 2D: Double MNIST, the `--no_norm` flag, and rotation subgroups

### The `--no_norm` flag was inverted (fixed)

In `experiments/double_mnist.py` and `experiments/medical_mnist2d.py` the flag was declared
`action="store_false"` while the config used `normalization = not args.no_norm`. So the basis was
**not** normalised by default and normalised only when `--no_norm` was passed. This has been so
since the initial commit (the paper's code). Affected: every `medical_mnist2d.py` run in this study
(MedMNIST3D, section 12, and MedMNIST2D, section 13), which did not pass the flag. The rerun with the
normalised basis (section 20) is 1–2 points better on average and leaves the conclusions unchanged. Now `--no_norm` is `store_true`, and the
Double MNIST sweep below uses the normalised basis.

`double_mnist.py` also gained `--likelihood`, `--legacy_kl`, `--eq_warmup`, `--save_stats`,
`--save_model`, `--pd` and `--eq_subgroup`; with wandb disabled it skips the per-epoch plots.
`medical_mnist2d.py` now sets the likelihood switches through `util.configure_likelihood` and saves
them in its config.

### Double MNIST (54 runs)

Two MNIST digits side by side, label the two-digit number (100 classes). Training data transforms
each digit separately: `r0` none, `rC4` 90° steps, `rSO2` continuous rotations, `f` adds random
flips. Models: fixed O(2), learnt O(2) with `-L 4 -L_out 4` (gridL4) or `-L 2 -L_out 4` (grid,
square), and a plain CNN (one seed). Runs `runs/dm_<data>_<model>_s<seed>`; analysis
`analysis/full_runs/analyse_2d.py dm_` → `analysis/dm_analysis.txt`.

Test accuracy at the best validation epoch, mean of two seeds:

| model | r0 | r0f | rC4 | rC4f | rSO2 | rSO2f |
|---|---|---|---|---|---|---|
| CNN | **0.958** | 0.888 | 0.868 | 0.723 | 0.795 | 0.606 |
| fixed O(2) | 0.834 | 0.431 | 0.366 | 0.367 | 0.372 | 0.357 |
| learnt, gridL4 | 0.950 | 0.920 | **0.908** | 0.843 | **0.892** | **0.824** |
| learnt, grid | 0.950 | **0.923** | 0.900 | **0.848** | 0.883 | 0.808 |
| learnt, square | 0.944 | 0.908 | **0.908** | 0.824 | 0.882 | 0.778 |

On the SO(2)- and O(2)-rotated test sets (rC4 / rC4f only): learnt 0.71–0.72 / 0.41 and 0.61–0.63 /
0.61–0.63, CNN 0.62 / 0.39 and 0.52 / 0.50, fixed 0.31 / 0.32.
- Learnt equivariance is best whenever the data is transformed, by 3–22 points over the CNN, the
  gap growing with the augmentation; with no transform the CNN is slightly better.
- Fixed O(2) fails (0.36–0.43): an O(2)-invariant network cannot read the digit order (below).
- The three learnt setups agree within about a point; square is 1–3 points lower with flips.
- λ per layer: the first layer stays almost exactly equivariant (eq at 90°/180° 0.98–1.00, mirrors
  0.85–0.99), the last breaks to about 0.8 (grid) and to about 0.53 for mirrors (square). This
  layer profile is nearly the same for every data transform: λ does not reflect how much symmetry
  the data has, as in 3D. Reading a two-digit number needs the late layers to break rotations
  whatever the augmentation.

### Rotation subgroups in 2D (`--eq_subgroup c4`)

Constraining λ to be invariant under a **normal** subgroup keeps whole irreps: the symmetry
guaranteed is the intersection of the kernels of the learnt irreps. For C_n in SO(2)/O(2) that
means the frequencies divisible by n, so `c4` keeps every layer exactly 90°-equivariant while 45°,
continuous rotations and (O(2)) the mirrors stay learnable. Non-normal subgroups (a single mirror,
D_n in O(2), any axis in SO(3)/O(3)) need the partial block projection of `SubgroupProjection`; in
O(3) the normal options are the inversion (even-parity irreps only) and SO(3) (l = 0 irreps only).
Names in `util.EQ_SUBGROUPS`: O(2) `so2`, `c2`, `c4`, `c8`, `d1`, `d2`, `d4`; SO(2) `c2`, `c4`, `c8`.
`c4` needs L ≥ 4 for any freedom. Test: `benchmarks/test_subgroup.py` section 5 (frequencies 1–3
exactly 0; point convolution exact at 90/180/270° and broken at 45° and the mirrors; the grid
`R2Conv` exactly 90°-equivariant, error 5e-7 against 1.4 unconstrained).

On Double MNIST (gridL4, two seeds) it hurts badly: rC4 0.908 → **0.471** (SO(2) test 0.71 → 0.37),
rSO2 0.892 → **0.459**. The constraint holds exactly (frequencies 1–3 stay 0); the task does not have
that symmetry globally. The data rotates each digit separately, and a 180° rotation of the image of
"ab" is "ba" with both digits rotated by another 180°, itself a valid training image. A network that
is C4-invariant as a whole cannot read the digit order, which caps the accuracy near
0.1 + 0.9 · 0.5 = 0.55. The unconstrained model keeps the early layers nearly equivariant and breaks
180° in the late layers. A global subgroup constraint fits only when the whole task has the
symmetry; here it would have to apply to the early layers only.

## 20. Follow-ups (2026-10-26): square recipe, data-initialised axis, per-layer subgroups, 2D nesting, MedMNIST rerun

All 3D runs `-g O3 --learn_eq -L 2 -L_out 4 --eq_warmup 10`; "recipe" = `--nest 10 --pd -align 0 -kl 1
-kl_U 1` (section 17). Lists `analysis/lists/{sqrec,axd,dmrec,dmc4l,medn,medn2}_*.txt`.

**Fixed on the way.**
- The PSD projection (`--pd`) returned NaN on the GPU for the all-zero blocks of a uniform likelihood
  under bf16 (the CUDA eigensolver); 8 of 9 `square`-recipe runs crashed in the warm-up. It now runs
  on the CPU in float64 with autocast off and skips zero blocks (blocks are at most (2L+1)², once per
  update). The earlier `--pd` runs (grid) trained without NaN and their likelihoods checked exactly
  positive definite, so their results stand.
- `medical_mnist2d.py` had no `--save_model` (which `train_many.sh` passes); added.
- argparse help containing `%` broke `--help` in four scripts; escaped.
- The learnable `escnn2.linear.Linear` rebuilt its fused basis map on every forward pass (~0.3–0.5 s
  per call): it passed a fresh `torch.zeros(1, 1)` as the sampling point, and the fused maps are keyed
  on the identity of the points. It now passes one buffer, so the map is measured once (later calls
  0.3 ms, output equal to the unfused path; test `benchmarks/test_linear.py`). Affects the MLP
  experiments and anything else built from learnable `Linear` layers.

### The recipe with `square`

| task | baseline grid | baseline square | recipe, grid | recipe, square |
|---|---|---|---|---|
| ModelNet10, best / last-5 | 0.925 / 0.915 (5 seeds) | – | 0.924 / 0.912 | **0.926 / 0.917** |
| ModelNet10-z (z test) | 0.894 / 0.883 (5) | 0.894 / 0.886 | 0.892 / 0.885 | **0.895** / 0.882 |
| chiral | 0.939 / 0.917 | 0.707 / 0.697 | 0.863 / 0.847 | **0.947 / 0.941** |

Yardstick (section 16): square recipe on ModelNet10 mean |e − f| 0.16, ratio 0.86 (grid recipe
0.18 / 0.78, baseline 0.23 / 0.66); ModelNet10-z ratio 0.85, z preference gap_e **0.48** (grid
recipe 0.41); chiral mean e 0.70 against mean f 0.76 (ratio 1.24; square baseline 1.73).
- **The recipe fixes square's chiral failure** (0.71 → 0.95, seeds 0.954 / 0.939 / 0.947), above
  even the grid baseline. The grid recipe is unstable on chiral (seeds 0.905 / 0.739 / 0.944).
- With the recipe, square matches or beats grid on all three tasks and gives the best calibration
  of any setting so far, with λ exactly what the layers use. **The default becomes square.**
- λ's task shape on chiral is still poor (r(e, g) 0.34): it breaks, but not specifically the
  reflections.

### Learnt subgroup axis initialised from the data (`--eq_axis_init data`)

`util.data_axis`: the mean over training clouds (with the training transforms) of the centred,
trace-normalised second-moment matrix; the eigenvector whose eigenvalue is furthest from the other two
(separation = that gap / the largest eigenvalue; below 0.05 the axis stays random).
`irreps_mapping.AXIS_INIT` sets the start of every `LearntAxis`. Grid, two seeds:

| task | fixed z axis | learnt, random start (per layer / shared) | learnt, data start (per layer / shared) |
|---|---|---|---|
| tilt: accuracy / r(e, g) | 0.98 / 0.92 | 0.98 / 0.64, 0.72 / 0.22 | **0.98 / 0.91, 0.99 / 0.92** |
| ModelNet10-z: accuracy / gap_e | 0.88 / 0.48 | 0.87 / 0.04, 0.81 / −0.13 | **0.87 / 0.44, 0.87 / 0.45** |
| final axis, angle to z | – | 61–90° | **0.4–5.5°** (shared 0.4–1.5°) |

- The data estimate is 1.5–4.3° from z (separation 0.23–0.31), and the shared axis then moves closer
  (tilt 4.3° → 0.4°): the axis gradient works once the start is in the right neighbourhood.
- A learnt axis started from the data equals knowing the axis. It needs data that single out an axis:
  for orient (the coordinate axes, D2h) the data are isotropic and the start stays random.

### Subgroup on the first layers only (`--eq_subgroup_layers N`)

`irreps_mapping.SUBGROUP_LAYERS`: only maps with layer index `layer_id % 100 % 10` < N are constrained.
Double MNIST, gridL4, c4, two seeds (test at best validation):

| c4 on | rC4 (SO(2) test) | rSO2 |
|---|---|---|
| no layer | 0.908 (0.712) | 0.892 |
| first 2 of 6 | **0.908** (0.714) | **0.894** |
| first 4 of 6 | 0.895 (0.697) | 0.877 |
| all 6 | 0.471 (0.373) | 0.459 |

Exact 90° equivariance of the early layers is free (it does not improve accuracy either); constraining
deeper layers costs, and all layers halve the accuracy (the late layers must break 180° to read the
digit order, section 19).

### Nesting in 2D (`--nest` on `double_mnist.py` / `medical_mnist2d.py`)

`get_nesting_loss` now supports O(2)/SO(2) (elements are built from each irrep map's own group). The 2D
recipe on Double MNIST (gridL4 `--nest 10 --pd -align 0`, two seeds): accuracy unchanged (rC4 0.906 vs
0.908, rSO2 0.894 vs 0.892), layers nested (viol 0.00 vs up to 0.07), λ exactly positive definite with
the mode at e; λ breaks somewhat more (last layer eq 0.70–0.71 vs 0.78–0.82). Note: exactly uniform λ
is the maximum of eq(h), so the nesting loss has no gradient on a layer that has not moved yet (in
training the task moves layers off uniform right after the warm-up).

### MedMNIST with the normalised basis

The rerun after the `--no_norm` fix (section 19), same settings, runs `*_norm_*` (test at best
validation; 3D: 6 datasets, learnt two seeds and fixed one; 2D: OrganA and Path):

| group | unnormalised → normalised (mean) |
|---|---|
| MedMNIST3D learnt | 0.773 → **0.792** |
| MedMNIST3D fixed | 0.708 → 0.714 |
| MedMNIST2D learnt (grid and square) | 0.810 → **0.820** |
| MedMNIST2D fixed | OrganA 0.659 → 0.663, Path 0.826 → 0.846 |

The normalised basis is mildly better (per dataset noisy: Organ3D +4.8, Adrenal +5.5, Synapse +2.8,
Nodule −1.4 to −2.1, Fracture and Vessel mixed). The conclusions stand: learnt far above fixed on
OrganMNIST3D (0.92 vs 0.52) and OrganAMNIST (0.82 vs 0.66), fixed still best on PathMNIST.

## 21. Equivariant transformers with a learnable degree of equivariance (branch `equivariant_transformers`)

Three attention layers built on escnn2's steerable filters. In each, query, key and value kernels share
one `layer_id`, so each layer learns one likelihood λ. At uniform λ the kernels are equivariant, dot
products between fields of the same type are invariant, and the attention weights are invariant; a
non-uniform λ relaxes the kernels and, through them, the attention. Full write-up with all numbers:
the "Learnt-Equivariance Transformers" report (`analysis/transformers/`, built by `collect.py` and
`build_report.py`).

**Layers.**
- `escnn2/pointconv/point_attention.py`: `R3PointAttention` / `R2PointAttention` (SE(3)-Transformer
  style; dot-product or MLP attention, `--arch attention`). Per-edge keys and values come from one sparse
  matrix of edge harmonics (`factorised.edge_messages`), with no per-edge filters. `DepthwisePointKernel`:
  one steerable kernel per field from a shared field-to-field basis (batched expansion).
- `escnn2/pointconv/equiformer.py`: `EquiformerBlock` after Equiformer v1 (equivariant layer norm, MLP
  attention with depthwise kernels plus steerable linear maps, gated feed-forward, pre-norm residual;
  one λ per block; gated instead of S² activation, which leaks equivariance). `--arch equiformer` adds
  `--blocks` blocks per encoder level on the downsampled centres.
- `escnn2/grid_attention.py`: `R2Attention` / `R3Attention`, local self-attention over a k^d window from
  the taps of the convolution's own filters, so it is equivariant exactly where the convolution is.
  `networks/networks_grid.py::SteerableGridNet` (`--net gridconv|gridattention` in the 2D scripts).

**Tests** (all pass): `test_point_attention.py` (factorised = per-edge reference 2e-7; equivariance
≤ 5e-7 at uniform λ, relaxed 0.13–0.89 otherwise; shared λ; gradients; bipartite edges),
`test_equiformer.py` (layer norm, MLP and depthwise attention, block, whole network invariant to 1e-6),
`test_grid_attention.py` (per-pixel reference; 90° rotations and mirrors in O(2), SO(2), O(3), SO(3);
checkpointing; whole networks), `test_linear.py`.

**Cost** (A100, bf16 training steps; `bench_point_attention.py`, `bench_grid_attention.py`): learnt vs
fixed 1.0–1.6× the time but 6–29× the parameters (the learnable basis is larger). Attention vs
convolution: 1.8× on point clouds, 6× on 56² images, 9.5× on 28³ volumes (3D attention needs a whole
A100 at batch 32). Point-cloud Equiformer runs leave the GPU mostly idle (108 W of 400 W, memory bus
8–14% busy: launch-bound), so pack more runs per GPU. `torch.compile` (`bench_compile.py`) does not help:
459 graphs / 458 graph breaks (escnn's Python bookkeeping, data-dependent shapes, torch_cluster
kernels, which are marked `torch.compiler.disable`), 9 minutes to compile, steps 1.7× slower. Grid
attention has since become 2–3.5× faster, and on grids regional compilation now pays off (section 22).

**Results** (best test accuracy, two seeds; learnt = the recommended recipe with `square`):

| task | fixed O(3): conv / attention / Equiformer | learnt: conv / attention / Equiformer |
|---|---|---|
| tilt | 0.35 / 0.36 / 0.35 | 0.99 / 1.00 / 1.00 |
| chiral | 0.53 / 0.52 / 0.51 | 0.81 / 1.00 / 1.00 |
| ModelNet10-z | 0.77 / 0.84 / 0.87 | 0.90 / 0.90 / 0.91 |
| OrganMNIST3D (grid) | 0.70 / 0.66 / – | 0.91 / 0.92 / – |
| NoduleMNIST3D (grid) | 0.86 / 0.83 / – | 0.85 / 0.85 / – |

- Learnt beats fixed where the task needs symmetry breaking, for all layers; fixed O(3) cannot solve
  tilt or chiral at any width (16-channel fixed controls, about half the learnt networks' parameters,
  stay at chance; on ModelNet10-z they close part of the gap: 13 → 8 points for conv, 5 → 1.7 for attention).
- Attention and Equiformer solve chiral in every seed; learnt convolutions are unstable there (five runs
  of one configuration: 0.95, 0.94, 0.95, 0.92, 0.69; GPU training is not bit-reproducible).
- Calibration: on ModelNet10-z λ is calibrated for every layer (|e − f| 0.15–0.19, z preference kept);
  on chiral attention lets λ overstate the breaking (mean e 0.28 against the network's 0.79); on tilt λ
  lacks the task's shape for every layer, as for convolutions.
- Double MNIST in `SteerableGridNet` (attention 15–27 points ahead of convolution) mostly measures that
  network's limits: it ends in a global mean, so digit positions are lost (the SteerableCNN reaches 0.91).

## 22. Scaling, a grid Equiformer, and faster attention (2026-10-27)

**How close the networks get to saturating an A100** (`bench_scale.py sweep`: bf16 training steps
until out of memory; `nvidia-smi` sampled every 100 ms; `bench_scale.py profile`: torch.profiler at the
largest size; results in `scale_results/`: `sweep_all.json` before the attention fix below,
`sweep_grid2d.json` / `sweep_grid3d.json` after it; Chrome traces not checked in).
- Point clouds (O(3), 1024 points per cloud) are bound by launches and Python overhead, not by the GPU.
  Convolution takes 34 ms (fixed) / 40 ms (learnt) per step from 32 to 256 clouds; at 512 clouds the SMs are
  20–64% busy at 137–197 W of 400 W. Attention scales roughly linearly from about 256 clouds and comes
  closest to saturating the GPU (82–92% SM at 512 clouds, 186–205 W). Equiformer has a floor of about
  160 ms per step (c4, 32 clouds) and reaches 266 ms at 512. The profile: 1758 (conv), 3170 (attention),
  7179 (Equiformer) kernels per step, GPU busy 51% / 86% / 79% at 512 clouds.
- `nvidia-smi`'s "utilisation" is the share of time any kernel runs, not how much of the chip it uses:
  90% at 200 W means small kernels that never fill the GPU. Read it together with the power draw.
- Grid convolution scales to 13.5k images/s (2D, 56², batch 2048: 93% SM, 252 W). Grid attention was
  limited by its own bookkeeping (below).

**A grid Equiformer** (`escnn2/grid_equiformer.py::GridEquiformerBlock`; `SteerableGridNet(layer="equiformer",
blocks=…)`): the point block's structure on grids. Pre-norm residual; `EquivariantLayerNorm` per position
(`normalise` now takes trailing spatial dimensions); dot-product grid attention; feed-forward of
pointwise steerable linear maps (`escnn2.linear.Linear`, applied as an einsum over channels) around a
gated non-linearity; one λ per block. Like the point network, each stage is an attention layer followed by
the blocks. Test: `test_grid_equiformer.py` (layer norm per position equals the point layer norm;
equivariance ≤ 3e-7 under 90° rotations, mirrors and the inversion for O(2), SO(2), O(3), fixed and learnt at
uniform λ; non-uniform λ breaks it (0.09–0.29); one λ per block with gradients; compiled = eager to 2e-7;
whole networks invariant to 5e-7).

**Built for regional compilation.** `GridAttention` and `GridEquiformerBlock` split their forward into
`expand()` (filters, matrices and biases from the parameters: everything that touches the learnt
likelihood's caches, refresh flags and fused maps, which `torch.compile` cannot trace) and `core(x, filters…)`
(plain tensors, fixed shapes). `compile_core()` compiles only the latter; `SteerableGridNet.compile_cores()`
does it for the whole network. The window offsets are passed in as constants: `itertools.product` inside the
traced function was the core's only graph break. Whole-model `torch.compile` gains nothing for the fixed
network (×1.05, many breaks at the escnn wrappers) and crashes TorchDynamo 2.5 for the learnt one (an
assertion on unpacking `*self.expand()` after a break).

**The grid attention was bound by bookkeeping, not arithmetic.** The first profile (2D learnt Equiformer,
batch 128: 231 ms GPU time per step) put 17% in the `index_add` that sums query·key over each head's
channels (a scatter, slow in bf16) plus 3% in its backward, 4% in the `alpha[j, head_of_v]` gather and most of
the rest in the per-offset loop's multiplies, accumulations, copies and fills; the matrix products took
about 6 ms, the filter expansion 27 ms (fixed: 7 ms). Compiling the cores could not help (×0.99–1.05): the
scatter does not fuse. The fix in `grid_attention._attend`, used when every head has the same number of
channels (`_uniform_width`; all our networks): the per-head sums are a reshape plus a sum and the weighting
of the values is a broadcast summed over all offsets at once; the shifted input copies are built directly in
the layout of the batched products (one copy fewer). Heads of unequal width keep the old path; both are
tested against the per-pixel reference (`test_grid_attention.py` 1.). The same change in
`PointAttention` (dot-product logits and the weighting of edge values; `test_point_attention.py` 2. covers
both widths); the edge-to-node scatter remains there.

Effect (A100, 2D O(2) 56², 3D O(3) 28³, 8 channels, median bf16 training step, `bench_compile_grid.py`;
"compiled" = `compile_cores()`, 1–3.5 minutes to compile, same first-step loss as eager to 1e-4):

| | before | after, eager | after, compiled cores |
|---|---|---|---|
| 2D attention, learnt, batch 128 | 122 ms | 58 ms | 48 ms |
| 2D Equiformer, learnt, batch 128 | 238 ms | 140 ms | 95 ms |
| 2D Equiformer, fixed, batch 128 | 220 ms | 122 ms | 78 ms |
| 3D attention, learnt, batch 8 | 280 ms | 93 ms | 68 ms |
| 3D Equiformer, learnt, batch 8 | 548 ms | 233 ms | 135 ms |

Peak memory falls too (3D attention at batch 8: 5.9 GiB eager, 2.9 GiB compiled; 2D attention at batch 1024:
27.8 → 20.1 GiB), and checkpointing now saves only about 10% of the time when turned off. Throughput at
the largest batch that fits: 2D attention 1304 → 2907 images/s (batch 1024), 3D attention 34 → 119
volumes/s (batch 32); the memory bus is now 73–87% busy, so attention is limited by moving its
`k^d · (I + O + K) · B · |grid|` activations, and stays 4–5× slower than convolution per image. Next step,
if needed: avoid materialising keys and values per offset (a fused kernel).


## 23. Larger windows, a second form of attention, power, and a steerable ViT (2026-10-27)

**Point 3 of section 22: contracting the filters on the other side** (`GridAttention(form=...)`,
`grid_attention._attend`). The keys of the steerable grid attention depend on the offset,
`k_iδ = K_K(δ) x_{i+δ}`, so `form="keys"` builds keys and values for every offset. `form="input"` (now the
default) never does: the logits are `(K_K(δ)ᵀ q_i)ᵀ x_{i+δ}`, a per-offset, per-head query of the input's
width, and the output is `Σ_δ K_V(δ)(α_iδ x_{i+δ})`, the attention-weighted shifted inputs times one matrix
per head. `form="auto"` picks per side whichever intermediate is smaller (`heads · I` against `K` / `O`; in
practice only the first layer). Both forms equal the per-pixel reference (≤ 3e-7, windows 3 and 5) and give
the same gradients (`test_grid_attention.py` 1.). Default changed to `input` because, compiled, it is the
fastest and most frugal everywhere, even where its intermediate is larger:

Learnt, A100, median bf16 training step and energy per step (power × time; power includes the GPU's idle
baseline of about 50–60 W; shared nodes vary ±10%), `bench_compile_grid.py`:

| | form | eager: ms, W, J | compiled cores: ms, W, J |
|---|---|---|---|
| 2D attention 3×3, batch 128 | keys / input / auto | 58, 207, 12.0 / 59, 171, 10.1 / 58, 165, 9.6 | 47, 215, 10.0 / **39, 169, 6.6** / 42, 185, 7.7 |
| 2D attention 5×5 | keys / input / auto | 113, 247, 27.9 / 99, 192, 18.9 / 92, 200, 18.3 | 81, 256, 20.8 / **52, 222, 11.5** / 59, 237, 14.1 |
| 2D attention 7×7 | keys / input / auto | 191, 263, 50.3 / 150, 239, 35.8 / 134, 223, 29.8 | 134, 289, 38.8 / **73, 250, 18.3** / 89, 267, 23.6 |
| 3D attention 3×3×3, batch 8 | keys / input / auto | 94, 210 / 75, 163 / 70, 162 | 71, 219, 15.6 / **48, 175, 8.4** / 50, 175, 8.7 |
| 3D attention 5×5×5 | keys / input / auto | 294, 255 (26.2 GiB) / 174, 221 (8.3 GiB) / 161, 204 (7.7 GiB) | 187, 293, 54.7 / **97, 249, 24.3** / 104, 254, 26.4 |

The time grows about with the window area; the input form's advantage grows with it (compiled 1.2× at 3×3,
1.8× at 7×7; 3D 5³ 1.9×), as does its memory saving in eager mode (3D 5³: 26.2 → 8.3 GiB). `auto` uses the
least memory where it differs. Equiformer blocks (wide in = out) with the input form: 2D 5×5 174 ms, 7×7 293 ms
compiled (8.6 / 16.5 GiB); the 3D Equiformer at 5³ does not fit in 40 GB at batch 8 (125 offsets × full width;
use `form="auto"` or smaller windows there).

**Power.** Compiled cores draw about what eager does (200–290 W, set mainly by the batch size and window), so
energy per step falls with the time: with `input` and compiled cores, 2D attention needs 45–64% less energy per
step than the original eager `keys` path. Nothing comes near the A100's 400 W: these layers are limited by
memory traffic (bus 50–87% busy), not by arithmetic.

**`torch.compile(mode="reduce-overhead")`** (CUDA graphs, `bench_compile_grid.py --modes regional-ro`):
0–7% faster than the default mode on the same models, within run-to-run noise; whether the graphs were
actually captured was not logged (check with `TORCH_LOGS=perf_hints`). After the fixes the cores are
memory-bound, not launch-bound, so there is little for CUDA graphs to remove.

### A patch-based steerable ViT

`escnn2/vit.py` (`SteerableViTBlock`, `RelativePositionBias`), `networks/networks_vit.py::SteerableViT`,
training `experiments/image_vit.py`, test `benchmarks/test_vit.py` (all pass, CPU and GPU).
- Patch embedding: a steerable convolution with kernel size = stride = patch (here 8 on 128², 16×16 tokens),
  then batch norm and a gated non-linearity. Global attention between tokens through
  `F.scaled_dot_product_attention`; query, key, value, output and feed-forward are pointwise steerable linear
  maps; heads take whole fields.
- Relative position bias `b_h(Δ)`: a steerable kernel from one scalar to one scalar per head on the
  `(2T-1)²` offset grid. Isotropic for fixed equivariance; a non-uniform likelihood makes it direction-dependent
  (test: 0.64 change under a 90° rotation). One likelihood per block, shared by the bias and all linear maps.
- Exactly invariant (at uniform λ) to the grid's 90° rotations and mirrors when the patch grid fits the image
  (≤ 2e-6, float32). Groups O(2), SO(2), D8, C8, D4, C4 and `trivial` (a plain ViT with the same structure).
- `expand()` / `core()` split as in the grid Equiformer; `compile_cores()`.

Data (`data/images.py`, prepared in a staging job; one `.npz` each in `datasets/images/`, raw downloads in
`datasets/images/raw/`): **Imagenette** (10 ImageNet classes, upright photos; 8523 / 946 / 3925 at 128²;
orientation is informative) and **Galaxy10 DECaLS** (10 morphologies; 14187 / 1772 / 1777 at 128², area
averaged from 256²; no preferred orientation). The whole dataset sits on the GPU as uint8; augmentation runs
there: pad-and-crop, flips, D4, or `rrc_flip` (random resized crop 25–100% area plus flips) with mixup /
cutmix (`--mixup`, `--cutmix`). `test_acc_rot90` (the test set rotated by 90°) measures orientation reliance.

Sizes (6 blocks = S, 12 = M, 8×8 patches): learnt O(2) 48 fields (192 channels) 2.15 / 4.26 M parameters;
fixed O(2) 48 fields 0.44 / 0.86 M; fixed O(2) 108 fields (432 channels) 2.14 / 4.26 M (parameter-matched);
plain ViT 192 fields (192 channels) 2.28 / 4.51 M (matched in width and parameters). Speed (A100, Imagenette
S, alone, compiled cores): 6.9 / 3.9 / 4.6 / 2.8 s per epoch for learnt / fixed 48 / fixed 108 / plain; four
runs sharing a GPU barely slow each other at 2 epochs, but in the 150-epoch runs (with evaluation every epoch
and the stronger augmentation) epochs take 2–4× longer, so give such jobs ~2× the naive time.

Runs (lists `analysis/lists/vit_{imagenette,galaxy10}_{S,M}.txt`, 150 epochs, recipe with a 15-epoch warm-up for
the learnt runs, `rrc_flip` + mixup 0.8 / cutmix 1.0): in progress on 2026-10-27. Early (seed 0, partial):
Imagenette S learnt 0.78 ≈ plain 0.78 > fixed 0.71–0.72; on 90°-rotated test images learnt and plain fall to
0.57, fixed keeps 0.72. Galaxy10: fixed O(2) ahead. Full results: the transformer report.

### Platonic Transformers with a learnable degree of equivariance

Separate repository (fork of github.com/niazoys/PlatonicTransformers, branch `learnable_equivariance`, at
`/gpfs/work3/1/hpmlprjs/partial_escnn/PlatonicTransformers`, own venv `.venv` with torch 2.4 and flash-attn
2.7.4); documented in its `docs/learnable_equivariance.md`. In short: for a finite group's regular
representation the equivariant linear map is the group average of `k W₀ k⁻¹`, so the learnable version is
`W = Σ_k λ(k) k W₀ k⁻¹` with λ a probability vector over the group (exact eq(h), KL and nesting), optionally
`W_eq + AB` (a low-rank adapter) and `tied_breaking` (the breaking's size tied to `‖W_eq‖`, so λ is the only
gate). Its image models were found not to be rotation-invariant (patch contents are copied to every group
element); a lifted patch embedding fixes that exactly for C4 / D4.

Results (2026-10-28; width 384, 12 blocks, two seeds; tables in the fork's docs and the transformer report):
learnt λ is the most accurate model on CIFAR-10 (D4: 0.928 against plain 0.903 and lifted D4 0.894) and
ScanObjectNN (octahedral: 0.845 against 0.801–0.832). Measured with every group element applied exactly
(`scripts/analyse_equivariance.py`), the untied λ predicts the network's invariance within 0.09 / 0.12 (r 0.999 /
0.92); tied at α = 0.1 it understates it (ScanObjectNN: e 0.18 against f 0.75), unlike the escnn layers
(section 24), where tying improved λ's calibration. Tied at α = 0.5 λ matches the CIFAR-10 network best of all
variants (mean |e − f| 0.025, r 0.995, accuracy 0.927) but still understates ScanObjectNN's invariance (e 0.23
against f 0.63, the two seeds disagree; accuracy 0.841). Run one Platonic experiment per GPU (two per A100: ~3.5×
slower each).

## 24. Tied symmetry breaking: the likelihood as the only gate (2026-10-27, branch `escnn_tied`)

**The problem.** A learnt layer's kernel is linear in the likelihood's normalised Fourier coefficients
(`fts_out`, the property the fused maps use): `K(w, λ̂) = K₀(w) + A_w λ̂_⊥`, with `K₀` from the trivial
coefficient (λ's mean: the equivariant part) and `A_w λ̂_⊥` from the others (the breaking). The breaking's size
is (how far λ is from uniform) × (the size of `A_w`), and the second factor is free: the weights can grow it
while λ stays near uniform, so the KL penalty stays small and λ's eq(h) reads near 1 while the layer breaks the
symmetry. Some basis elements contribute only to the breaking (no equivariant part); growing their weights
inflates it directly. This is one reason how far λ moves depends on the network's gain (section 16) and why λ
over- or understates the measured equivariance in places.

**Tied breaking** (`escnn2/tied_breaking.py`, `TIED_BREAKING = alpha`, CLI `--tied_breaking ALPHA` in every
training script via `util.configure_likelihood`; off by default):
`K = K₀ + α ‖K₀‖ A_w λ̂_⊥ / n(w)`, `n(w)² = mean_p ‖A_w z_p‖²` over `TIED_PROBES = 4` fixed unit probe
coefficient vectors `z_p` (an estimate of `‖A_w‖_F / √F_⊥`). The breaking is exactly zero at uniform λ and grows
with `λ̂_⊥` (roughly `α ‖K₀‖ ‖λ̂_⊥‖`); scaling the weights only scales the whole kernel. Norms are per layer, not
per irrep pair (some pairs, e.g. between different irreps in pointwise maps, have no equivariant part; tying them
individually would forbid their breaking). The parts are evaluated through the layer's own expansion with
injected coefficient vectors (`fused_basis._inject_fts_out`, as the fused maps are measured), so every
expansion path works; `2 + P` expansions per step instead of 1. Hooked into `_RdConv.expand_parameters`
(R2Conv, R3Conv, grid attention), `Linear.expand_parameters` and the point convolutions' `expand_probe_filter`
(point attention); not into `DepthwisePointKernel` or the implicit kernels.

Pitfall found on the way: with gradients enabled, `IrrepsMapFourierBLact._needs_refresh` treats an `fts_out`
without autograd history as stale and recomputes it, which silently overwrote injected vectors (the fused-map
builder measures under `no_grad` and never hit this). Injected vectors now carry the live `fts_out`'s history
(`v + 0 · fts_out`).

**Measurement.** `tied_breaking.breaking_fraction` / `util.layer_breaking_fractions(model)`: `‖K − K₀‖ / ‖K‖`
per learnt layer, tied or not, saved in the point scripts' run stats (`breaking_fraction`).

**Tests** (`test_tied_breaking.py`, fused maps on and off; R2Conv O(2) / SO(2), R3Conv O(3), Linear O(3),
R3PointConv O(3)): unchanged when off (≤ 2e-7); `K = K₀` at uniform λ, tied or not; homogeneous in the weights;
multiplying the breaking-only weights by 10 raises the untied breaking fraction from 0.14–0.86 to 0.82–0.998
and leaves the tied one unchanged (third decimal); gradients reach weights and λ; a point network trains and is
unchanged by tying at the uniform start (8e-7).

**Batched expansions** (`TIED_BATCHED`, default on). The equivariant part and the probe kernels are linear in
the injected coefficients, so they are one expansion vmapped (`torch.func.vmap`) over the `1 + P` vectors; if an
operation in the expansion is not vmappable it falls back to one by one with a warning (`test_tied_breaking.py`
9. checks batched = one by one and that vmap really ran). Two changes made the expansion vmappable:
`irreps_mapping._NO_REFRESH` (maps with an injected `fts_out` are never refreshed; a vmapped tensor cannot carry
the autograd-history trick) and the block assembly in `BlocksBasisSampler` allocating its filter with
`zeros_like` from the first block (so it is batched under vmap; identical otherwise).

Cost (A100, bf16 training steps, `bench_tied.py`; tied α = 0.1):

| | untied | tied, one by one | tied, batched |
|---|---|---|---|
| point conv (32 × 1024 points) | 39 ms | ×1.72 | ×1.28 |
| point attention | 68 ms | ×1.92 | ×1.41 |
| grid conv 2D (56², batch 128) | 22 ms | ×1.67 | ×1.32 |
| grid conv 3D (28³, batch 8) | 31 ms | ×1.53 | ×1.23 |
| ViT (128², batch 64) | 110 ms | ×2.54 | ×1.78 |

Memory +0.2–0.6 GB with batching.

Superseded by the Gram tie (section 25): one expansion per step, MedMNIST3D ×3.94 → ×1.06.

**Two bugs found by the first runs** (both fixed, both tested):
1. `_RdPointConv.train(False)` cached its probe filter by calling the expansion directly, bypassing the tying, so
   evaluation ran untied filters for networks trained tied: test accuracy collapsed after the warm-up (ModelNet10-z
   0.82 → 0.15) while training accuracy kept rising. The saved models were fine (training used the tied
   filters); re-evaluated with the fix. Test 7: eval mode uses the same kernel as training, every layer kind.
2. A kernel that is exactly zero (the ViT's zero-initialised position kernel) gave a 0/0 = NaN gradient through
   `‖K₀‖` and `n(w)` (escnn's batch norm then asserts); the norms are ε-smoothed now. Test 8.

**Choosing α.** With a moderate random λ perturbation (0.2 on `fts_in`, square), α = 0.5 already gives breaking
fractions of 0.85–0.90, so α ∈ {0.1, 0.5} were compared.

**Results** (conv, 4 channels, the recipe: square, PD, nesting, warm-up 10; two seeds; lists
`analysis/lists/tb_*.txt`; accuracy of the final model and the calibration yardstick, `analysis/cal/tb_*.json`):

| | untied | tied α = 0.1 | tied α = 0.5 |
|---|---|---|---|
| tilt: accuracy | 0.992 | 0.992 | 0.990 |
| tilt: r(e, f) / r(e, g) / gap_e | 0.49 / 0.23 / 0.22 | 0.62 / 0.34 / 0.51 | 0.49 / 0.23 / 0.28 |
| chiral: accuracy | 0.920 (0.953, 0.887) | 0.916 | 0.936 |
| chiral: r(e, f) / mean abs(e − f) / r(e, g) | 0.32 / 0.45 / 0.26 | 0.52 / 0.27 / 0.47 | 0.48 / 0.25 / 0.43 |
| ModelNet10-z: accuracy | 0.875 | 0.865 | 0.890 |
| ModelNet10-z: r(e, f) / mean abs(e − f) / gap_e | 0.68 / 0.18 / 0.48 | 0.68 / 0.16 / 0.54 | 0.61 / 0.18 / 0.41 |

- Accuracy is unchanged within seed noise.
- λ follows the network and the task better when tied, most clearly on chiral and at α = 0.1. One untied chiral
  seed shows the failure mode the tying removes: λ claims nearly complete breaking (mean e 0.11) while the network
  keeps 0.75 (ratio 3.6).
- On tilt, tied λ prefers rotations about z more strongly (gap_e 0.51 against 0.22), the task's symmetry.
- ModelNet10-z, where λ was already calibrated, barely changes.
- Two seeds: moderate evidence (see the full comparison below).

**Tied against untied on every experiment of the reports** (2026-10-28; 86 runs, lists `analysis/lists/tied_B/`,
prefixes `td_` = a report experiment with `--tied_breaking 0.1` added, `tdB_` = same-batch untied / tied pairs for
ModelNet10/40 aligned / z / SO(3)-augmented, orient, ShapeNet and QM9 with the recipe; the 12 that timed out reran from
`retry_timeout/`). They used the four-probe tie, and the calibration yardstick evaluated them with it
(`TIED_METHOD=probes` in the environment, read by `analysis/full_runs/functional.py`; the saved configs do not record
the tie's implementation). Calibration jobs 28655648 / 28655649, `analysis/cal/td*.json`; ShapeNet is not covered by
the yardstick (the segmentation network has no `n_clouds`) and QM9 has no predictive distribution.

| | untied | tied α = 0.1 |
|---|---|---|
| ModelNet10 aligned / z (recipe, 3 seeds) | 0.914 / 0.881 | 0.903 / 0.874 |
| ModelNet10 SO(3)-augmented | 0.770 | 0.759 |
| ModelNet40 aligned / z / augmented (1 seed) | 0.874 / 0.843 / 0.659 | 0.817 / 0.835 / 0.643 |
| ShapeNet mIoU / QM9 MAE meV (1–2 seeds) | 0.717 / 190 | 0.696 / 217 |
| MedMNIST3D CNN, mean of 6 | 0.791 | 0.781 (−4.0 to +1.3) |
| Double MNIST SteerableCNN 90° / rotated | 0.908 / 0.882 | 0.890 / 0.863 |
| Double MNIST grid conv / attention, 90° | 0.373 / 0.644 | 0.304 / 0.572 |
| ViT Galaxy10-M / Imagenette-M | 0.764 / 0.793 | 0.795 / 0.781 |
| orient, tilt, chiral (point attention / Equiformer), MedMNIST2D, grid MedMNIST3D, ViT-S | — | within ±1.5 points |

Point tasks: final epoch in the training orientation; other scripts: their stored best test accuracy (ViT: test at
best validation).

Calibration, tied / untied: SO(3)-augmented ModelNet10 / 40 |e − f| 0.03 / 0.43 and 0.03 / 0.70 (mean e 0.96–0.97
against 0.19–0.48, network f 0.90–1.00); ModelNet40-z r(e, f) 0.71 / 0.36, z gap of λ 0.33 / 0.00; point attention on
chiral r(e, f) 0.39 / 0.00, r(e, g) 0.39 / 0.00, on tilt r(e, f) 0.54 / 0.31; aligned ModelNet10 |e − f| 0.21 / 0.16 and
aligned ModelNet40 0.33 / 0.22 (tied overstates the breaking, ratio 1.2–1.6); orient mean e 0.41 / 0.93 against f 0.56;
Equiformer unchanged. Breaking fraction on augmented data 0.002–0.004 tied against 0.45–0.94 untied. Cost (same-batch
pairs): +0–10 % step time, +15–40 % memory; MedMNIST3D 31–36 GB against 10 GB (probe tie; the Gram tie removes this).

- Accuracy is not free: about −1 point on average, −2 to −10 on Double MNIST, −5.7 on aligned ModelNet40 and +27 meV
  on QM9 (single seeds); Galaxy10-M +3.
- Tying removes the unneeded breaking on rotation-augmented data, the clearest effect: λ stays near uniform as the
  invariant network does. It also makes λ pick up the z preference on ModelNet40-z and the task's pattern with point
  attention on chiral and tilt.
- Where the network breaks a lot (aligned ModelNet, orient), tied λ overstates the breaking.
- Recommended: `--tied_breaking 0.1` when λ is to be read on rotation-augmented or partly symmetric data, at about 1 point
  of accuracy; untied for the 2D grid networks or when accuracy matters most. The best α is open (Platonic: α = 0.5
  calibrated better than 0.1 on CIFAR-10, section 21).

## 25. Tied breaking in one expansion: the Gram tie (2026-10-28, branch `tied_gram`)

**Why.** The tie of section 24 evaluates the layer's expansion `2 + P = 6` times per step (equivariant part,
breaking, four probes for `n(w)`), batched with `torch.func.vmap`. On heavy 3D layers this is expensive: the
MedMNIST3D network (`SteerableCNN3D` O(3), 28³, batch 32) ran at ×3.94 the untied step time with 35.8 GiB peak
memory, because the vmapped batch of six kernels ran out of memory and fell back to one expansion at a time
(tied MedMNIST3D runs needed one run per GPU).

**Idea.** The kernel is linear and homogeneous in `fts_out`, so the tied kernel is the ordinary expansion at
rescaled coefficients:

`K₀ + s A_w λ̂_⊥ = K(λ̂_triv + s λ̂_⊥)`, with `s = α ‖K₀‖ / n(w)`:

one expansion, as untied. No subtraction `K − K₀`, so the rounding problem section 24 avoids does not return.
The scalar `s` needs `‖K₀‖` and `n(w)`, and both are quadratic forms in the weights with matrices that are
constant after construction. The irrep-pair blocks of a `BlocksBasisSampler` fill disjoint parts of the kernel,
and the fields of one irrep pair share one basis (`k` elements), so per block

- `‖K₀‖² = Σ_{t,t'} λ̂_t λ̂_t' Σ_n c_nᵀ G⁰_{tt'} c_n` (`t` the trivial coefficients, `c_n` the weights of one
  field pair, `G⁰_{tt'} = B_tᵀ B_t'`),
- `n(w)² = Σ_n c_nᵀ G^⊥ c_n / F_⊥`, `G^⊥ = Σ_{f ⊥} B_fᵀ B_f`,

with `B_f` the block's basis sampled at the unit coefficient vector `e_f` (the layer's own sampling: the grid,
the point `Linear` uses, or the harmonic probe of the point convolutions). `n(w)` is now exact: the
expectation of section 24's probe estimate, `‖A_w‖_F / √F_⊥`.

**Implementation** (`escnn2/tied_breaking.py`, `TIED_METHOD = "gram"`, the default; `"probes"` is section 24's,
kept for A/B and used for layers without block structure). The hooks pass a `GramSpec(sampler, block_basis,
weights)`: `_RdConv`, `Linear`, `_RdPointConv` (probe filter and its eval cache) and `DepthwisePointKernel`
(weights `(fields, dim)`, one tie over all fields as before).

- The Gram matrices are measured once per layer (first tied step) and cached on the module (a plain attribute,
  not in the state dict). Each unit vector is sampled under `vmap` in chunks of at most `GRAM_CHUNK_BYTES =
  256 MiB`; a unit vector reaches only the basis elements whose tensor product contains its irrep (none beyond
  the bandlimit, since `fts_out` runs to `L_out`), so only the Gram matrix of the non-zero columns is
  accumulated. First version: chunks of 16 unit vectors in float64 needed 53 GB for one MedMNIST3D layer (one
  block, `k` = 7664, `o·i` = 432, 125 grid points: 1.6 GB per unit vector); then a 2 GiB budget left a one-off
  9–10 GiB peak.
- Per step, the blocks are grouped by basis size `k` and each group's quadratic forms are one gathered `einsum`
  (padding indices point at an appended zero). Per-block einsums made it launch-bound: the first version was
  slower than the batched probes on every network (point conv ×1.37 against ×1.21).
- The masks and trivial indices are cached per module as device tensors (the first version indexed with a
  boolean mask, a device-to-host sync per layer per step).

**Tests.** `test_tied_breaking.py` with the Gram tie as default: all checks pass, fused maps on and off. New
check 10: the Gram tie equals the exact reference `K₀ + α ‖K₀‖ A_w λ̂_⊥ / n(w)` with `n(w)²` summed over every
non-trivial unit vector, to 1–2e-7 in the kernel and the gradients to the weights and λ (R2Conv O(2) / SO(2),
R3Conv O(3), Linear O(3), R3PointConv O(3)). It also shows how far the 4-probe estimate of section 24 was off:
−0.3 % to −21 % in `n(w)` (worst on R2Conv O(2): −21 % and −16 %), so in those layers section 24's tie
scaled the breaking up to ~27 % more than α intends (`s` ∝ 1/`n(w)`). `test_tied_models.py` (all 12 report networks, GPU): all pass,
including check 2 on the point Equiformer (34 tied layers, 9 without a breaking part).

**Cost** (A100 40 GB, bf16 training steps, `bench_tied.py --methods batched,gram`; tied α = 0.1; "first step"
includes measuring the Gram matrices):

| | untied | probes, batched (section 24) | Gram |
|---|---|---|---|
| point conv (32 × 1024 points) | 38.5 ms, 0.6 GiB | ×1.20, 1.0 GiB | ×1.18, 2.0 GiB |
| point attention | 67.7 ms, 1.9 GiB | ×1.28, 2.7 GiB | ×1.24 |
| grid conv 2D (56², batch 128) | 22.1 ms, 1.2 GiB | ×1.25, 1.3 GiB | ×1.25, 1.3 GiB |
| grid conv 3D (28³, batch 8) | 29.4 ms, 0.8 GiB | ×1.25, 1.9 GiB | ×1.19, 2.0 GiB |
| ViT (128², batch 64) | 110.6 ms, 2.3 GiB | ×1.63, 2.3 GiB | ×1.63, 2.4 GiB |
| **MedMNIST3D** (`SteerableCNN3D`, 28³, batch 32) | 132 ms, 10.5 GiB | **×3.94, 35.8 GiB** | **×1.06, 11.6 GiB**; first step 27 s |

(point attention with the Gram tie was measured at the 2 GiB budget; its peak there included the measurement.)

- On heavy layers the tie is now almost free: MedMNIST3D ×3.94 → ×1.06 and a third of the memory.
- On the small benchmark networks it is as fast as the batched probes, not faster. They are launch-bound
  (profile of grid conv 2D: about 12 ms GPU against 27 ms CPU per untied step); the remaining ×1.2 is the tie's
  own small elementwise ops (quadratic forms, `s`, the rescaled coefficient vectors) and their backward, not the
  expansion. These are a pure tensor function of (weights, Grams, `fts_out`, masks), so `torch.compile` could
  fuse them (not done).
- Memory: the stored Gram matrices (up to ~1500² per irrep-pair block in the point convolutions) add 1–1.4 GiB
  on the small networks.

**Consequence for the runs.** Runs with `--tied_breaking` from before this change (the `tb_*` runs of section
24 and the `td_*` / `tdB_*` reruns of the report experiments) used the probe estimate of `n(w)`; their α is
effectively up to ~27 % larger in layers where the estimate was low. `TIED_METHOD = "probes"` reproduces them.
