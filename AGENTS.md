# AGENTS.md

Research repo implementing arXiv:2406.03946 — "A Probabilistic Approach to Learning the Degree of Equivariance in Steerable CNNs". Extends the `escnn` library so each layer learns *how* equivariant it is, parameterized as a learnable probability distribution over the group in Fourier space.

## Environment / how to run

- Use the project venv interpreter: `/home/larsve/projects/thesis_venv/bin/python` (py3.12, torch 2.5.1+cu124, escnn 1.0.11). Don't use system python.
- No packaging, no setup.py/pyproject, no lint/test runner. This is a script repo. `escnn` is installed as an external dep; `escnn2/` is the local override layer.
- Experiment scripts live in `experiments/` and do `sys.path.append("..")`, so **run them from inside `experiments/`** as the CWD, e.g. `/home/larsve/projects/thesis_venv/bin/python vector_mlp.py -e --learn_eq -p <wandb_project>`. Scripts are argparse + wandb driven.
- `escnn` import emits TensorFlow/oneDNN noise to stderr; harmless.

## Core architecture (where the actual science is)

The novel code is in `escnn2/`, which shadows/extracts from escnn for learnable equivariance. Layers with the **same `layer_id` share a single learnable degree of equivariance**.

Pipeline (Linear/conv → basis → learnable Wigner–Eckart):
1. `escnn2/linear.py`, `r2convolution.py`, `r3convolution.py` — public modules accepting `learnable_eq=`, `prelim=`, `layer_id=`. When `learnable_eq=True` they use `BlocksBasisSampler` (`basissampler_blocks.py`) instead of the normal `BlocksBasisExpansion`.
2. `kernels_on_point.py` / `kernels/` r2/r3 — pick `LearnableWignerEckartBasis` (new method) or `PrelimLearnableWignerEckartBasis` (`learnable_basis.py`, preliminary approach, Appendix F.2).
3. `escnn2/kernels/wignereckart_solver.py` — `LearnableWignerEckartBasis` (active) calls the irrep map. **Careful:** only the top classes (`LearnableWignerEckartBasis`, `LearnableRestrictedWignerEckartBasis`, plus vendored `WignerEckartBasis`/`RestrictedWignerEckartBasis`) are active; everything suffixed `OLD`/`OLDOLD` below is deprecated dead code — don't edit or import it.
4. `escnn2/kernels/irreps_mapping.py` — the heart: `IrrepsMapFourierBLact` maps basis irrep → CG-decomposition irrep using the learnable Fourier coefficients. Also `kl_divergence()` (smoothness loss between adjacent layers / uniform) and `get_distribution()` (visualization).
5. `escnn2/kernels/fouriernonliniearity.py` — `FTSoftmaxNormalisation` (softmax over the group, i.e. forces a true likelihood), `InvFourier`.

## Gotchas an agent will miss

- **Misspelled filenames** (keep the exact names): `fouriernonliniearity.py` (note the typo), `wignereckart_solver.py` (note: *wigner eckart* with a `k`). There is also a `wignereckart_solver_old.py` — read-only legacy.
- **Caching / backprop logic** in `IrrepsMapFourierBLact`: irrepmap matrices are cached and only recomputed when a `fts_in` grad-hook sets `set_grad_flag.recompute_ft[map]=True` (see `set_grad_flag`). `fts_in` are the raw (unnormalized) Fourier coeffs; `fts_out` come from forwarding through the FT softmax. If you change features/losses touching equivariance, keep the recompute-cache semantics or gradients/refresh behavior breaks silently.
- Instances are memoized via class-level `_generator`/`_cached_instances` keyed on `(layer_id, group, L)`. See `IrrepsMapFourierBLact._generator`.
- `wignereckart_solver.py:47` — `direct_sum()` still has a stray debug `print(matrices[0])`.
- Networks (e.g. `networks/networks.py:O2SteerableMLP`) derive `layer_id` with an offset `self._id_offset = 100*iteration`, so ids stay unique across repeated runs/seeds. Shared-vs-per-layer equivariance is controlled by `layer_id` and the `one_eq`/`channel_splits` flags.
- Performance is hand-tuned (`torch._dynamo.config.cache_size_limit=200`, `opt_einsum`, fused `sample_harmonics` einsums, cached `change_of_basis` buffers registered with prefixed names like `_change_of_basis_<jbasis><jcg>`). Preserve base/common naming when editing the basis sampler.

## Conventions

- Imports of the override code come from `escnn2.*`, not `escnn.*`.
- `layer_id` is the only mechanism that ties layers together for shared equivariance — keep it explicit.
- Verification without a test suite: modules expose `check_equivariance()` (e.g. `Linear`, `FTSoftmaxNormalisation`) — use these to sanity-check partial-equivariance behavior after edits.
