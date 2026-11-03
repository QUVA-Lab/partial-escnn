# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this project is

Research implementation of **"A Probabilistic Approach to Learning the Degree of Equivariance in Steerable CNNs"** (ICML 2024, [arXiv:2406.03946](https://arxiv.org/abs/2406.03946), Veefkind & Cesa). It extends [escnn](https://github.com/QUVA-Lab/escnn) so that the *degree* of $(\mathbb{R}^n,+)\rtimes H$ equivariance ($H \le O(n)$) becomes a **learnable, layer-wise** quantity rather than a hard architectural constraint.

The core idea: escnn solves the kernel constraint by averaging over the group with the uniform (Haar) measure $\mu(h)=1$. Here that measure is replaced by a learnable likelihood $\lambda(h)$ over the group, parameterised by its **Fourier coefficients**. A uniform $\lambda$ recovers exact equivariance; a peaked $\lambda$ relaxes it. Because $\lambda$ lives in Fourier space, its coefficients slot directly into the Wigner-Eckart solution as the irrep-to-irrep mapping matrices $c^{jj'}$ — the kernel basis stays analytically derived, only the mapping between irreps becomes parameterised.

`escnn2/` is a **partial fork**: it shadows a handful of escnn modules (gspaces, kernel solvers, basis expansion, conv layers) and imports everything else from the installed `escnn` package. It is not a standalone library.

## Environment & commands

There is no `setup.py`/`pyproject.toml` — the repo is run in place against a pre-built venv:

```bash
VENV=/home/larsve/projects/thesis_venv/bin/python   # Python 3.12, torch 2.5.1+cu124, escnn 1.0.11
```

**`escnn2` and `escnn2/kernels` have no `__init__.py`** (implicit namespace packages). Always import by full module path — `from escnn2.r2convolution import R2Conv`, `from escnn2.kernels.irreps_mapping import IrrepsMapFourierBLact`. Only `escnn2/gspaces/` has an `__init__.py` and re-exports (`rot2dOnR2`, `flipRot2dOnR2`, `rot3dOnR3`, …).

**Experiment/plot scripts must be run from their own directory** — they rely on `sys.path.append("..")` to find `escnn2/`, `networks/`, `data/`, and the sibling `util.py`:

```bash
cd experiments
$VENV double_mnist.py --learn_eq -g SO2 -L 4 -L_out 4 -kl 3 -align 5 -m disabled
$VENV medical_mnist2d.py --learn_eq -g O2 -m disabled
$VENV angle_mnist.py ...     # single-rotation-angle MNIST
$VENV vector_mlp.py ...      # MLP (Linear layer) experiments
```

All training scripts log to **wandb**; pass `-m disabled` (`--mode_wandb`) for local runs, `offline` on compute nodes without network. `run_experiments.py` / `double_mnist_script.py` just shell out to these scripts line-by-line from `hparams*.txt` sweep files (**not checked in** — you must create them).

**Tests: `tests/` is the pytest suite** (pytest and pytest-xdist are installed in the venv). Run from the repo root:

```bash
$VENV -m pytest -n 12                  # everything; CUDA-only tests skip on a CPU node (~20 min on 12 rome cores)
$VENV -m pytest -m "not slow" -n 12    # the quick part
sbatch experiments/slurm/pytest_gpu.sh # on one A100 (~32 min): the CUDA tests, and the device-generic ones on the GPU
```

It ports every `benchmarks/test_*.py` script (same checks and thresholds except where a comment in the test says why; one test module per script, same name) and adds `test_irreps_map.py`, `test_layers.py`, `test_training_wiring.py`. The scripts stay as verbose CLI tools (README section 4; `test_numerics.py --save` writes the goldens the suite compares against); `benchmarks/conftest.py` keeps pytest from collecting them. `tests/conftest.py` isolates the process-global state: take layer ids from the `lid` fixture and network iterations from `iteration` (or `_helpers.new_layer_id` / `new_iteration` in module-scoped fixtures), never literals; every module switch (`LIKELIHOOD`, `SUBGROUP`, `FUSE_*`, `TIED_BREAKING`, ...) is reset to its default around each test, so tests can set them freely; TF32 is switched off and escnn's shared basis cache (`_stored_filters`) emptied before every test. Markers: `cuda` (skipped without a GPU), `slow` (> ~1 min on a CPU). Device-generic tests take the `device` fixture (CUDA when available).

The `*test*.py` files under `experiments/` are ad-hoc scripts:

```bash
cd experiments
$VENV 2dtest.py      # R2Conv(learnable_eq=True) smoke test + fwd/bwd timing loop
$VENV 3dtest.py      # same for R3Conv
$VENV cnn_test.py    # SteerableCNN + KL loss wiring
$VENV mlp_test.py    # Linear / MLP path
$VENV cnn_profile.py # torch.profiler → tensorboard trace (path hardcoded to /home/larsve/log/)
```

Correctness of a change is checked with **equivariance error**, not unit tests:
- `module.check_equivariance()` on any escnn `EquivariantModule` (conv layers, and `FTSoftmaxNormalisation` which has its own tolerant implementation).
- `experiments/plot_r3_eq_error.py` and `experiments/util.py::log_equivariance_error` sweep group elements and plot the error curve.

Note that partially-equivariant layers are **only approximately equivariant by design** — an exactly-zero equivariance error only holds when $\lambda$ is uniform (i.e. at initialisation). Judge changes by comparing against a reference run, not against zero.

`retrieve_results/` and `plots/` are post-hoc analysis: they pull finished runs from the wandb API (`lveefkind/<project>`) and render the paper figures. They need wandb credentials and won't run offline.

## Architecture: how learnability threads through the stack

The learnable machinery is switched on by a single flag that propagates down five layers. Follow it in this order when tracing a bug:

```
R2Conv/R3Conv/Linear(learnable_eq=True, layer_id=…, L=…, L_out=…)   escnn2/{r2,r3}convolution.py, linear.py
  └─ _RdConv.__init__  → BlocksBasisSampler (instead of escnn's BlocksBasisExpansion)   escnn2/rd_convolution.py
       └─ GSpace._basis_generator(learnable=True, layer_id, **mapping_kwargs)   escnn2/gspaces/{r2,r3}.py
            └─ kernels_*_act_R{2,3}  → Learnable[Restricted]WignerEckartBasis   escnn2/kernels/{r2,r3}.py
                 └─ IrrepsMapFourierBLact  → c^{jj'} matrices   escnn2/kernels/irreps_mapping.py
                      └─ FTSoftmaxNormalisation  → normalises λ̂   escnn2/kernels/fouriernonliniearity.py
```

`mapping_kwargs` is an untyped `**kwargs` passthrough the whole way down; `L` and `L_out` ride along inside it. A typo in a kwarg name surfaces as a confusing `TypeError` deep in `kernels_*_act_R2`, not at the conv constructor.

### The three files that matter most

**`escnn2/kernels/fouriernonliniearity.py`** — makes $\lambda$ a genuine probability distribution.
`FTSoftmaxNormalisation` takes the raw (unnormalised) Fourier coefficients, does an inverse Fourier transform onto a finite grid over the group (matrix `A`), applies a softmax in the group domain, and transforms back (least-squares pseudo-inverse `Ainv`). Two by-products are stashed on the module for the loss terms: `self.z` (log partition function) and `self.identity_val` (deviation of $\lambda(e)$ from the max, used by the alignment loss). `out_irreps`/`L_out` lets the normalised output carry a different bandlimit than the input. `InvFourier` is the read-only counterpart used to sample $\lambda$ for plots.

**`escnn2/kernels/irreps_mapping.py`** — `IrrepsMapFourierBLact` is *the* learnable object.
- `self.fts_in` (`nn.Parameter`) holds the unnormalised Fourier coefficients, initialised to **uniform** $\lambda$ (1 on the trivial irrep, 0 elsewhere) — so training starts from an exactly equivariant model.
- `forward(j_basis, j_cg)` returns the mapping matrix $c^{jj'}$: for each irrep ψ in the bandlimited tensor product $j\otimes j'$ take λ's Fourier block ∫λ(g)ψ(g)dg (`get_fourier_transforms`, via the per-irrep maps of `_fourier_block_maps`), block-diagonalise them, and multiply by the change of basis.
- **Fourier convention (bug fixed 2026-10-21, benchmarks/README.md sections 0b and 15).** λ = A·`fts_out` is defined by escnn's Fourier convention (`_build_kernel`: F_ψ = √d ∫λψᵀ), but the Wigner-Eckart solver needs ∫λψ. Until the fix the blocks were passed as they are, so the layers used λ_layer(g) = Σ_ψ √d_ψ [ψ-part of λ](g⁻¹) (SO(2): √2 λ). That λ_layer is about twice as peaked as the λ that is normalised, regularised and analysed, and signed even for `square`. Since the initial commit, so the paper's code too. Now the solver gets ∫λψ exactly and the layers use λ itself; this is the only version (test: `benchmarks/test_fourier_convention.py`). Runs from before the fix lack `fourier="fixed"` in their saved likelihoods. Their accuracies stand, but their λ statistics describe the normalised λ, not what the layers used. Analyse them through `irreps_mapping.legacy_layer_coefficients` (`analyse.layer_coeffs` in the analysis directory does this automatically).
- Irrep pairs whose bandlimited tensor product is empty are recorded in `empty_tensor_prod` and short-circuit to a zero-width tensor. Callers must tolerate `shape[0] == 0`.
- `kl_divergence(other)` implements the paper's regulariser against a previous layer's map (detached) or against uniform when `other is None`. The estimator is chosen by the module switch `KL_ESTIMATOR` (`"auto"` default: fine-grid quadrature for SO(3)/O(3), the original estimator -- exact there -- for 2D and finite groups; `"legacy"` reproduces old runs, CLI `--legacy_kl`). The original estimator is biased on SO(3)/O(3) (drift of `fts_in[0]`, negative values for peaked likelihoods); see benchmarks/README.md section 11.
- `get_distribution(...)` samples the learnt $\lambda$ per rotation axis (and optionally over the whole 3D group via Euler vectors) for visualisation.
- **Caching / recompute protocol (easy to break):** a module-level `_RECOMPUTE_FT` dict (also reachable under its old name `set_grad_flag.recompute_ft`) plus a backward hook on `fts_in` marks an instance dirty. `get_fourier_transforms` only re-runs the (expensive) softmax normalisation and only clears the `self.c` / `self.psi_fts` caches when the flag is set or the device changed. Consequence: **the normalisation is refreshed once per parameter update, not once per forward pass**. In a forward-only loop (no `.backward()`, as in the timing loops in `2dtest.py`) $\lambda$ never refreshes — fine for benchmarking, wrong if you're measuring accuracy.

**`escnn2/kernels/wignereckart_solver.py`** — the solver, ~2800 lines of which only two classes are live:
- `LearnableWignerEckartBasis` — for $G$ acting directly (e.g. O(2) on R²).
- `LearnableRestrictedWignerEckartBasis` — for $G < G'$, building the $G$-steerable basis implicitly from a $G'$-steerable one (e.g. SO(2) ≤ O(2), all the discrete subgroup cases). This is the path most experiments take.

Everything else in the file is **dead code kept for reference**: `WignerEckartBasis`, `RestrictedWignerEckartBasis` (unmodified copies of escnn's), and anything suffixed `OLD`/`OLDOLD`. Same for `escnn2/kernels/wignereckart_solver_old.py` and `escnn2/learnable_basis.py::PrelimLearnableWignerEckartBasis`. Don't "fix" them.

In both live classes the hot path is `coeff(idx_basis, idx_cg_j)` → `sample_harmonics(points, out)`: contract the Clebsch-Gordan coefficients with the $c^{jj'}$ from the irrepmap (and, in the restricted case, the irrep-restriction coefficients `id_coeffs_*`), then contract against the sampled steerable harmonics `Ys`. `attrs_j_iter` / `attrs_j` / `dim_harmonic` must stay consistent with the tensor layout produced by `sample_harmonics` — the basis-element attribute dicts are what `BlocksBasisSampler` uses to lay out the weight vector, so an off-by-one there corrupts weights silently rather than raising.

### Sampler vs. expansion

Vanilla escnn precomputes the steerable basis once into a tensor (`BlocksBasisExpansion`). Here the basis *depends on parameters*, so it must be rebuilt every forward pass: `escnn2/basissampler_blocks.py::BlocksBasisSampler` and `escnn2/basissampler_singleblock.py::SingleBlockBasisSampler` re-sample on a grid of points passed in at call time. Implications:

- `_RdConv` converts `self.grid` to a `torch.Tensor` in the learnable path (it stays numpy otherwise) and calls `basisexpansion(weights, grid)`.
- `block_basissampler` is constructed with `recompute=True`, bypassing the `_stored_filters` reuse cache.
- `normalise_basis=True` (default) calls `BlocksBasisSampler.normalize(grid)` **once at construction** under `no_grad`, freezing per-element norms into a `norms` buffer. Changing the grid later invalidates them.
- Layer construction is therefore slow and forward passes are dominated by basis resampling, not convolution.

### `layer_id`: shared degree of equivariance (and global state)

Layers with the same `layer_id` share one `IrrepsMapFourierBLact`, i.e. one learnt $\lambda$. Sharing is implemented with **process-global caches**:

- `IrrepsMapFourierBLact._cached_instances`, keyed `(layer_id, str(group), L)`.
- `Learnable*WignerEckartBasis._cached_instances`, keyed `(basis, psi_in.id, psi_out.id, layer_id)`.
- `_RdConv._layer_ids` is a **class-level set**; when `layer_id=None` the layer takes `max(existing)+1`, so IDs auto-increment across every conv ever constructed in the process.

So building two models in one process silently makes them share equivariance parameters unless IDs are disjoint. `networks/networks_cnn.py` handles this with an explicit `id_generator = lambda layer, channel: (channel*10 + layer*(not one_eq)) + 100*iteration` — the `100*iteration` offset is what keeps repeated runs in a sweep from colliding. Preserve that pattern when adding networks or scripts that build more than one model.

### Losses (`experiments/util.py`)

The regularisers are not inside the modules; the training loop must assemble them:

```python
irrepmaps = get_irrepsmaps(model)                 # collects all IrrepsMapFourierBLact submodules
kl_loss, kl_uniform = get_kl_loss(irrepmaps)      # per-layer KL vs. layer_id-1; vs. uniform for the first
shift_loss = get_shift_loss(irrepmaps)            # alignment loss: -activation.identity_val
loss = task_loss + config.kl_div*kl_loss + config.kl_uniform*kl_uniform + config.alignment_loss*shift_loss
```

`get_kl_loss` pairs layers by `layer_id` and `layer_id - 1`, so **non-contiguous layer IDs silently fall back to the uniform prior**. Both loss helpers read state (`activation.z`, `fts_out`, `identity_val`) written during the forward pass — call them *after* the forward, never before. Corresponding CLI flags: `-L`, `-L_out`, `-kl`, `-kl_U`, `-align`, `--learn_eq`, `--one_eq`, `--no_norm`.

The point-cloud scripts (`modelnet_points.py`, `point_tasks.py`) add opt-in controls on the likelihood's optimisation, from `util.py`: `--eq_warmup E` (`drop_eq_grads`: λ stays uniform for E epochs), `--eq_wd` (`make_optimizer`: decoupled weight decay on `fts_in`) and `--class_fn` (`get_class_function_loss`). **Recommended setup for 3D (benchmarks/README.md section 12): `-L 2 -L_out 4` and a warm-up of about 10–20% of the epochs**; the script defaults (`-L_out 2`, no warm-up) are kept for reproducibility. At `L_out 2` the likelihood the layers use (`A @ fts_out`) is not a density for peaked layers, and without the warm-up λ breaks symmetry the task does not need (SO(3)-augmented data, QM9). The warm-up is not a complete fix (wide SO(3)-augmented ModelNet40 still breaks), and of the alternative normalisations only `square` keeps the learnt λ identical to what the layer uses (`quadrature`/`smoothed` let the exact density run away beyond `L_out`); keep `L_out` ≥ 2 `L`. Read λ through eq(h) = 1 − TV(λ, λ(h⁻¹·)) (a layer is h-equivariant iff λ(h⁻¹g) = λ(g); for pre-fix runs use λ_layer), not through how far it is from uniform alone: how far it moves depends on how much the rest of the network amplifies it. Further options (benchmarks/README.md section 16), on both point-cloud scripts:
- `--eq_subgroup NAME [--eq_axis z|learn|shared]` constrains every λ to be invariant under a subgroup K, so the layers can break the symmetry only down to K. Module switch `irreps_mapping.SUBGROUP`; names in `util.EQ_SUBGROUPS` (also O(2)/SO(2): `c4` etc., on `double_mnist.py` / `medical_mnist2d.py` too), or any escnn subgroup id; `SubgroupProjection` parametrises `fts_in` with `torch.nn.utils.parametrize`, so use `im.likelihood_parameters()` / `im._leaf()`, not `im.fts_in`, when you need the leaf parameter. For a normal K (C_n in 2D, the inversion or SO(3) in O(3)) this keeps whole irreps. A learnt axis from a random start stays near it (README section 16); start it from the data (`--eq_axis_init data`, `util.data_axis`, `irreps_mapping.AXIS_INIT`) and it matches a fixed axis (section 20). `--eq_subgroup_layers N` (`irreps_mapping.SUBGROUP_LAYERS`) constrains only layers with index `layer_id % 100 % 10` < N. On all layers it only fits tasks with that symmetry globally (Double MNIST rotates digits separately; `c4` on all layers halves the accuracy, on the first two it is free). Test: `benchmarks/test_subgroup.py`.
- `--head_norm {bn,bn_noaffine,none,spectral}` controls the head's gain.
- `--calib W` adds a self-calibration loss: λ's network-level eq(h) is pulled towards the measured functional agreement (`util.get_calibration_loss`).
- `--nest W` (`util.get_nesting_loss`, README section 17; O(3)/SO(3) and, on the 2D scripts, O(2)/SO(2)) penalises a layer for being more equivariant to an element than the previous layer (a layer cannot use symmetry an earlier layer broke; the KL term does not enforce this). Removes the regains at no accuracy cost and improves calibration a little. Elements come from a fixed GPU bank (`util.ElementBank`); `util.layer_equivariance` gives per-layer eq(h). Check on saved runs: `analysis/full_runs/nesting.py`. Test: `benchmarks/test_nesting.py`.
- `--pd` (`irreps_mapping.POSITIVE_DEFINITE`, `PSDProjection`, README section 18) keeps every λ a positive-definite function by projecting each Fourier block onto the PSD cone at every refresh: mode exactly at e, and a high λ(h) only if the layer is nearly h-equivariant (Krein). It fixes the gauge the alignment loss fixes softly: translating every λ by g₀ only conjugates the network by g₀, so the task cannot pin the mode (SO(3)-augmented data without alignment: the mode drifts). Do not reintroduce a B Bᵀ factorisation: its saddle at the uniform start kept the likelihoods uniform. The projection runs on the CPU in float64 (the CUDA eigensolver gave NaN for zero blocks under bf16). Recommended as `--pd -align 0` (no accuracy cost: five seeds on ModelNet10, −0.04 to +0.15 points): the alignment loss itself makes λ break symmetry on rotation-augmented data, where the network is invariant. Check on saved runs: `analysis/full_runs/pd_check.py`. Test: `benchmarks/test_positive_definite.py`.
- `util.configure_likelihood(config)` sets all likelihood module switches from a config (`likelihood`, `legacy_kl`, `eq_subgroup`/`eq_axis`/`eq_subgroup_layers`, `pd`); every training script and the analysis use it.
- The calibration yardstick is `analysis/full_runs/calibration.py`.

**Current recommendation** (benchmarks/README.md, "Recommendations" at the top, with the evidence): `-g O3 --learn_eq -L 2 -L_out 4 --likelihood square --eq_warmup <10–20%> -kl 1 -kl_U 1 --nest 10 --pd -align 0` (tested together on ModelNet10, ModelNet10-z and chiral: baseline accuracy or better, square's chiral failure fixed, nested layers, best calibration; keep the inter-layer KL: with `-kl 0` the last layer runs away; the grid recipe is unstable on chiral); `--eq_subgroup` with a fixed axis when the whole task has that symmetry, with `--eq_subgroup_layers 2` when only locally, with `--eq_axis shared --eq_axis_init data` when the axis is unknown (README section 20); `--calib 10` when λ must match the network quantitatively (4× training time); not `--eq_wd`, `--class_fn`, head gain control, quadrature / smoothed / sos, or a learnt subgroup axis from a random start.

Alternative normalisations of λ on SO(3)/O(3) (prototype): module switch `irreps_mapping.LIKELIHOOD` / CLI `--likelihood {grid,quadrature,smoothed,square,sos}` (`square`/`sos`/`quadrature` also for SO(2)/O(2), incl. `medical_mnist2d.py`) (`QuadratureNormalisation` in `fouriernonliniearity.py`; tests `benchmarks/test_likelihood.py`; benchmarks/README.md section 13). Default `grid` is the original.

The alignment loss keeps the mode of $\lambda$ at the identity so the learnt degree of equivariance stays interpretable. To make it stable, `IrrepsMapFourierBLact` requests `use_identity_grid=True` (formerly `identity_grid`; `FTSoftmaxNormalisation` swallows unknown kwargs into `**grid_kwargs`, so the old name is not an error at the call site), which adds ~100 extra samples clustered near the identity; it also picks grid `type="thomson"` for 3D groups (with a doubled sample count to compensate for the non-uniform grid) and `"regular"` otherwise.

### Point clouds (`escnn2/pointconv/`)

`R2PointConv` / `R3PointConv` mirror escnn's point convolutions (PyTorch Geometric `MessagePassing`, same API) with `learnable_eq`/`layer_id`/`L`/`L_out` and an optional `out_coords=` for bipartite edges. The basis must be sampled at the edge offsets, which change every call, so it is never fed to the grid-keyed fused maps: instead a fixed **harmonic probe** (`SingleBlockBasisSampler.set_harmonic_probe`, `BlocksBasisSampler.expand_on_probe` / `compute_harmonics`) gives `filter(P) = Y(P) @ D`, and the messages are computed by `escnn2/pointconv/factorised.py` without per-edge filters (sparse CSR). `SingleBlockBasisSampler.forward(points, dynamic=True)` is the direct, uncached path (used by the per-edge reference). `FACTORISED_POINTCONV = False` switches to escnn's per-edge computation. Tests: `benchmarks/test_pointconv.py`; benchmark: `benchmarks/bench_pointconv.py`; network `networks/networks_point.py`; training `experiments/modelnet_points.py` (data in `data/modelnet/`, downloaded by PyTorch Geometric). See benchmarks/README.md section 10. `networks_point.py` also has `SteerablePointSegNet` (part segmentation); both networks use **gated non-linearities by default**: `activation="fourier"` (`FourierELU` on a 40-point grid) leaks enough non-equivariance that a "fixed" O(3) network learns orientation labels, which invalidates it as a baseline. Check the invariance of any new architecture numerically (rotate the input; compare the output change with the spread over samples) before a learnt-equivariance experiment. Do that on the GPU: the radius graph keeps at most `max_num_neighbors` neighbours, chosen in point-index order on the GPU but by a coordinate-dependent tree search on the CPU, so on the CPU rotations change the graph and GPU-trained models see different neighbourhoods (benchmarks/README.md section 10). `-g SO2z` (rotations about z only) is the fixed reference for axis-specific tasks (`--rot_train z`, `synthetic_tilt`; section 14). `experiments/point_tasks.py` trains the synthetic ground-truth tasks (`data/synthetic_points.py`), ShapeNet part segmentation and QM9. `experiments/slurm/train.sh NAME SCRIPT args` submits a training run to gpu_h100. Findings and recommended setup: benchmarks/README.md section 12.

### Equivariant transformers (branch `equivariant_transformers`, README section 21)

`escnn2/pointconv/point_attention.py` (`R3PointAttention`, `DepthwisePointKernel`), `escnn2/pointconv/equiformer.py` (`EquiformerBlock`, `EquivariantLayerNorm`) and `escnn2/grid_attention.py` (`R2Attention`, `R3Attention`) build attention from the steerable filters; query, key and value share one `layer_id`, so one λ per layer, and the layers are exactly equivariant at uniform λ. Point networks: `--arch attention|equiformer` (`--heads`, `--blocks`, `--attention mlp|dot`); 2D scripts: `--net gridconv|gridattention` (`networks/networks_grid.py`). Tests: `test_point_attention.py`, `test_equiformer.py`, `test_grid_attention.py`. Pointwise steerable linear maps need escnn's 0-dimensional gspace (`point_attention.point_type`). Graph utilities and sparse products are marked `torch.compiler.disable`; whole-model `torch.compile` breaks into ~460 graphs and is slower, so do not rely on it. Grids: `escnn2/grid_equiformer.py` (`GridEquiformerBlock`, `SteerableGridNet(layer="equiformer")`, test `test_grid_equiformer.py`); grid attention and the block split into `expand()` (λ-dependent, eager) and `core()` (pure tensors), and `SteerableGridNet.compile_cores()` compiles only the cores (1.2–1.7× on top of eager; whole-model compile does not help). Grid and point attention use views instead of scatters when all heads have the same width (`_uniform_width`); keep that path when editing `_attend` (README section 22, `bench_compile_grid.py`, `bench_scale.py`). `GridAttention(form=...)`: `"input"` (default) contracts the offset-dependent filters with the query and with the attention-weighted inputs instead of forming keys/values per offset; fastest and least energy everywhere once compiled (windows 3–7 in 2D, 3–5 in 3D); `"keys"` is the original; `"auto"` saves memory for wide layers with large 3D windows (README section 23).

Patch-based steerable ViT: `escnn2/vit.py` (`SteerableViTBlock`, `RelativePositionBias`: per-head bias = a scalar→scalar steerable kernel over token offsets, isotropic when fixed), `networks/networks_vit.py::SteerableViT` (groups O2/SO2/D8/C8/D4/C4/`trivial` = plain ViT), training `experiments/image_vit.py` (data on the GPU, `--aug rrc_flip --mixup --cutmix`, reports `test_acc_rot90`), test `benchmarks/test_vit.py`. Datasets Imagenette and Galaxy10 at 128² as single `.npz` files in `/gpfs/work3/1/hpmlprjs/partial_escnn/datasets/images/` (`data/images.py prepare ...`, run in a staging job). Sizes and timings: README section 23; 150-epoch runs with 4 per GPU take 2–4× the solo epoch time.

Tied breaking (`escnn2/tied_breaking.py`, `--tied_breaking ALPHA` in every training script through `util.configure_likelihood`, off by default): the breaking part of a learnt kernel (`K − K₀`, everything beyond λ's trivial Fourier coefficient) is rescaled to `α ‖K₀‖ × (λ-dependent direction)`, so the weights can no longer inflate the breaking while λ stays near uniform. Default `TIED_METHOD = "gram"` (README section 25): the kernel is linear in `fts_out`, so the tied kernel is one ordinary expansion at rescaled coefficients `λ̂_triv + s λ̂_⊥`, `s = α ‖K₀‖ / n(w)`, with `‖K₀‖` and the exact `n(w)` from quadratic forms in the weights with per-irrep-pair Gram matrices measured once (first tied step, cached on the module) — hooks pass a `GramSpec(sampler, block_basis, weights)`; MedMNIST3D ×1.06 instead of ×3.94, small nets ×1.2 (launch-bound). `"probes"` (section 24: `2 + P` expansions, 4-probe estimate of `n(w)`, up to ~27 % off) reproduces runs from before 2026-10-28 and is used for layers without a `GramSpec`. Both inject `fts_out` vectors into the layer's expansion; injected vectors must carry autograd history or `_needs_refresh` overwrites them, and `irreps_mapping._NO_REFRESH` guards them. `util.layer_breaking_fractions(model)` gives `‖K − K₀‖/‖K‖` per layer. Keep the expansion vmappable (Gram measurement and the probe path vmap over coefficient vectors; no in-place writes into tensors not derived from the batched input). Every eval-mode cache of a kernel (e.g. `_RdPointConv.train(False)`) must go through `tied` with its `GramSpec`. Tied vs untied on every report experiment (README section 24, 86 runs `td_*` / `tdB_*`): about −1 point accuracy on average (−2 to −10 on Double MNIST, the 2D grid networks worst); on rotation-augmented data tied λ stays near uniform like the invariant network (|e − f| 0.03 against 0.43–0.70) and it finds z / chiral structure more often, but it overstates the breaking where the network breaks a lot (aligned ModelNet, orient). `--tied_breaking 0.1` when λ is to be read on augmented or partly symmetric data; untied for 2D grid networks or when accuracy matters most; best α open (Platonic: α = 0.5 calibrates CIFAR-10 within 0.03, section 21). The saved configs do not record `TIED_METHOD`: evaluate runs from before 2026-10-28 with `TIED_METHOD=probes` in the environment (read by `analysis/full_runs/functional.py`, so by `calibration.py` and `functional.py`). Tests `test_tied_breaking.py` (check 10: Gram = exact reference) and `test_tied_models.py` (all 12 report networks), cost `bench_tied.py --methods batched,gram`. Analysis scripts read the repo path from `PARTIAL_ESCNN_REPO` (default the main checkout); `experiments/slurm/train_many.sh` from `REPO_DIR`.

Platonic Transformers with a learnable degree of equivariance live in a separate fork, `/gpfs/work3/1/hpmlprjs/partial_escnn/PlatonicTransformers` (branch `learnable_equivariance`, own `.venv`; see its `docs/learnable_equivariance.md`).

### Other subsystems

- `escnn2/implicit_kernels/` — alternative kernel parameterisation by an equivariant MLP over coordinates (`ImplicitConv`, `ImplicitKernel`, `MLP`) instead of an analytic basis; also honours `learnable_eq`. Reached via `--implicit` in the experiment scripts.
- `escnn2/linear.py` + `escnn2/kernels_on_point.py` — the `Linear` (0-dimensional base space) equivalent, used by the MLP experiments.
- `networks/networks_cnn.py` — all CNN architectures (`SteerableCNN`, `SteerableCNN3D`, `SteerableCNN3DResnet`, plus `SteerableRPP*` Residual-Pathway-Prior baselines and plain-CNN controls). Very repetitive by design: each block repeats the conv/dropout/batchnorm/activation stanza with its own `layer_id`, so edits usually need applying to every block.
- `data/` — `MNIST_Double`, ModelNet, and synthetic vector datasets.

## Performance work

**Read [`benchmarks/README.md`](benchmarks/README.md) first** — it is the working log for the GPU-efficiency effort on this branch: the profiling diagnosis, the optimisations now in place, the correctness tests, the measurement pitfalls, and a prioritised list of what is left. Summary of what landed:

- The basis reconstruction is linear and homogeneous in the irrep mapping's normalised Fourier coefficients (`fts_out`), and everything else in it is constant after construction. Two levels of fusion exploit this by *measuring* that constant map from the original code: `escnn2/fused_basis.py` (basis-level, collapses a layer to one GEMM, memory-budgeted) and `_CoeffFusionMixin` in `escnn2/kernels/wignereckart_solver.py` (coeff-level, ~20x cheaper in memory, used when the basis-level map is over budget).
- The original per-irrep-pair implementations survive as `_coeff_reference` and are what the constant maps are measured from — do not delete them.
- Both are switchable for A/B work: `escnn2.basissampler_singleblock.FUSE_LEARNABLE_BASIS` and `escnn2.kernels.wignereckart_solver.FUSE_COEFF`.
- Round 2 added: a single-node, cross-layer batched softmax normalisation (`_BatchedFTSoftmaxFn`, `FUSE_NORMALISATION`), out-of-place basis assembly replacing escnn's in-place slice writes (`OUT_OF_PLACE_ASSEMBLY`), and a direct-sum-level fusion for layers over the basis-level memory budget (`escnn2/fused_directsum.py`, `FUSE_DIRECT_SUM`). The likelihood path (normalisation, KL, fused GEMMs) is forced to fp32 under autocast on purpose — see README section 7.
- Result: 2D `SteerableCNN` 400 → 16.5 ms (fixed: 14.2), 3D `SteerableCNN3D` 693 → 31 ms (fixed: 20.4); at batch ≥256 learnable ≈ fixed. Verified with `test_fused_equivalence.py`, `test_numerics.py`, `test_normalisation.py`, `test_network_equivalence.py` (whole nets, lock-step, with a conditioning control — these nets amplify float32 roundoff ~1000× in backward, so judge against that, not 1e-7) and `test_amp.py`.
- **Fixed bug (2026-10-22):** in `double_mnist.py` and `medical_mnist2d.py` `--no_norm` was `store_false` with `normalization = not args.no_norm`, so the basis was unnormalised by default (since the initial commit). Every `medical_mnist2d.py` run before the fix (MedMNIST3D and 2D) used an unnormalised basis; the rerun with the normalised basis is 1–2 points better on average, conclusions unchanged (README section 20).
- `experiments/medical_mnist2d.py` trains under autocast (always did, fp16 + GradScaler); it now takes `--amp {fp16,bf16,off}` and `--save_stats PATH` (timings, memory, learnt likelihoods). A 3D comparison (README section 8) found bf16 reproduces fp32's learnt likelihoods, while fp16 differs only because `GradScaler` skips early steps. `medmnist` is not installed in the venv.
- **Fixed bug:** until round 2, `SteerableCNN3D.__init__` stored `self.learn_eq = (learn_eq,)` (and `normalise_basis` likewise) — a truthy 1-tuple — so it always built learnable layers. 3D non-resnet "fixed equivariance" runs from before the fix were actually learnable (README section 0).

Earlier context, still relevant to anyone reading the git history:

- Both live `sample_harmonics` implementations now take a single contiguous *view* of all coefficient blocks for a basis harmonic out of the fused constant map (`_coeff_group`) and feed one `einsum("lmno,qio->qlimn", coeff_all, Ys)`. Before the fusion work they rebuilt each block and `torch.cat`-ed them, which is where the per-block device-to-device copies came from.
- An earlier attempt (commit `d545764`) additionally cached `coeff_all` per forward pass, keyed on `id(points[js[0]])`, and wrapped the contraction in `@torch.compile(mode="reduce-overhead")`. Commit `11b1e9e` **reverted both** — check `git show d545764` before re-proposing that approach.
- `LearnableRestrictedWignerEckartBasis.coeff` explicitly disables `torch.backends.opt_einsum` around its 3-operand einsum (opt_einsum's path search costs more than it saves at these tiny shapes). `torch._dynamo.config.cache_size_limit = 200` at module scope accommodates the many distinct shapes.
- `_cache_cg_and_id_coeffs` plus the large commented-out `sample_harmonics` in `LearnableRestrictedWignerEckartBasis` are an **abandoned** block-diagonal fusion attempt, left in place as a record. It is not called by anything live.
- Profile with `experiments/cnn_profile.py` (tensorboard trace) or the timing loops in `2dtest.py`/`3dtest.py`. When benchmarking with `torch.compile`, `torch.compiler.cudagraph_mark_step_begin()` is needed before each iteration to avoid cudagraph aliasing errors.
