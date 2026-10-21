# GPU efficiency of the learnable degree of equivariance

Working log for the optimisation of the learnable-equivariance path (the
`learnable_eq=True` route through `escnn2/`). It records the diagnosis, what was
changed, the measured effect, how correctness was verified, and where to pick the
work up next.

All numbers below were measured on one **NVIDIA H100 (95 GB)**, PyTorch 2.5.1+cu124,
using the venv at `/home/larsve/projects/thesis_venv`.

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

No pytest in the venv, so these are plain scripts returning exit codes.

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
  a layer is exactly h-equivariant iff λ(h⁻¹g) = λ(g). Report it for small and large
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
| ModelNet10, grid | 0.88–0.89 | 0.84–0.86 | 0.83–0.84 | 0.83–0.86 | 0.38 | 0.97–0.98 |
| ModelNet10, square | 0.75–0.77 | 0.67–0.70 | 0.63–0.68 | 0.63–0.69 | 0.41 | 0.99 |
| ModelNet40, grid | 0.27 | 0.26 | 0.15 | 0.15 | 0.64 | 0.65 |
| ModelNet40, square | 0.31 | 0.29 | 0.15 | 0.13 | 0.58 | 0.63 |
| tilt, grid | 0.84–0.90 | 0.82–0.84 | 0.81–0.84 | 0.79–0.86 | 0.39–0.42 | 0.93–0.99 |
| tilt, square | 0.74–0.78 | 0.69–0.70 | 0.66–0.68 | 0.65–0.69 | 0.40–0.41 | 0.96–0.99 |

- **As a function, the learnable network finds the right symmetry.** It matches the ideal fixed
  SO2z network on every task: robust to rotations about z, failing under tilts (SO(3) test at
  the SO2z level), and far above fixed O(3), which cannot use the upright orientation.
- **λ gets the direction right, but not the shape.**
  - *Direction:* on ModelNet10 and the tilt task the preferred rotation axis is z in every seed
    and both normalisations (|axis · z| 0.93–0.99). Unlike the arbitrary axis on SO(3)-augmented
    data, this axis means something.
  - *Shape:* λ is only weakly concentrated on that axis (eigenvalue 0.38–0.42; 1 would be a pure
    SO(2)_z ridge). Rotations about z stay only somewhat more equivariant than rotations about x
    / y (grid: 0.88–0.89 against 0.84–0.86 on ModelNet10).
  - *Mirrors:* the mirrors containing z are as broken as the xy-plane mirror, although the tilt
    task is symmetric under them.
  - *Why:* λ breaks the z rotations as well, only less, and the network then learns the z
    invariance from the rotated training data. That is the same unneeded breaking as on
    SO(3)-augmented data, limited here but not removed by the warm-up.
- **ModelNet40 breaks almost everything** (eq down to 0.13–0.31, axis not aligned with z: 0.63–0.65)
  and still reaches the SO2z accuracy on z-rotated clouds: there the invariance comes from the
  weights, not from λ.
- **`square` relaxes more than `grid`** (as on the other tasks) with the same direction, and
  shows the z preference a little more clearly (gap between z and x / y rotations 0.07–0.09
  against 0.02–0.04).
- **What would sharpen the subgroup structure:**
  - a stronger regulariser against breaking that the data does not need (KL weight, a longer
    warm-up);
  - a prior favouring λ that is constant along a subgroup;
  - a larger band limit (`L_out`), so a ridge along SO(2)_z can be represented more sharply
    than at L 2.
