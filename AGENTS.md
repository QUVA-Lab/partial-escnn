# AGENTS.md — partial-escnn

Research repo extending [escnn](https://github.com/QUVA-Lab/escnn) with **learnable degree of equivariance** via Fourier-space parameterisation (ICML 2024, [arXiv:2406.03946](https://arxiv.org/abs/2406.03946)).

## Environment

```bash
source /home/larsve/projects/thesis_venv/bin/activate
```

Dependencies: Python ≥3.10, PyTorch, escnn. The escnn package must be importable alongside the local `escnn2` overrides.

## Architecture

```
escnn2/            # Overrides & extensions of escnn — the core novelty
  kernels/
    irreps_mapping.py         # IrrepsMapFourierBLact — learnable distribution over group
    fouriernonliniearity.py   # FTSoftmaxNormalisation, InvFourier — Fourier↔group transforms
    wignereckart_solver.py    # LearnableWignerEckartBasis — bridges irreps via learnable distribution
    r2.py, r3.py              # Overridden kernel bases for R2/R3
  kernels_on_point.py         # Dispatches to LearnableWignerEckartBasis (or PrelimLearnableBasis)
  learnable_basis.py          # PrelimLearnableWignerEckartBasis (Appendix F.2)
  basissampler_blocks.py      # BlocksBasisSampler — overrides escnn BasisExpansion for learnable case
  basissampler_singleblock.py
  r2convolution.py            # R2Conv — extends _RdConv with learnable_eq flag
  r3convolution.py            # R3Conv — likewise for 3D
  rd_convolution.py           # _RdConv — abstract base, handles learnable_eq branch
  linear.py                   # Linear — pointwise (0D) with learnable_eq flag
  gspaces/                    # Overridden GSpace classes (R2, R3)
  implicit_kernels/           # ImplicitConv alternative approach (experimental)

networks/
  networks_cnn.py             # SteerableCNN, SteerableCNN3D, SteerableRPP, CNN, ResNet variants
  networks.py                 # O2SteerableMLP, MLP
  pointcnn.py                 # PointCNN for SO(3) point clouds

experiments/                  # Scripts: each is a standalone entry point with argparse
  double_mnist.py             # MNIST Double experiment
  medical_mnist2d.py          # MedMNIST 2D/3D experiment
  angle_mnist.py              # MNIST angle classification
  vector_mlp.py               # Vector MLP regression
  util.py                     # Shared: KL loss, shift loss, accuracy, set_seed, test_eq
  *test*.py                   # Manual test/smoke scripts (not unit tests)

data/                         # MNIST_Double, VectorDataset, ModelNetDataLoader
plots/                        # Visualisation scripts
retrieve_results/             # Result extraction from wandb logs
```

## How the learnable equivariance works

The key concept: each layer learns a probability distribution over the group via Fourier coefficients. The `IrrepsMapFourierBLact` module (in `irreps_mapping.py`) stores learnable unnormalised Fourier coefficients (`fts_in`), normalises them through `FTSoftmaxNormalisation` into a proper distribution, then uses these to compute coefficients between basis irreps and Clebsch-Gordan irreps in `LearnableWignerEckartBasis.sample()`.

When fully equivariant: the distribution is uniform → standard escnn Wigner-Eckart.
When less equivariant: the distribution is peaked → the kernel constraint is relaxed for some group elements.

Layers with the same `layer_id` **share the same distribution**. Layer IDs are auto-assigned sequentially unless explicitly specified. KL divergence loss between adjacent layer distributions encourages gradual relaxation, regularised by shift loss.

## Usage patterns

Convolutions/Lines take `learnable_eq=True` plus `L` (input bandlimit) and `L_out` (output bandlimit) kwargs for the Fourier bandlimiting. These are forwarded to `IrrepsMapFourierBLact._generator()`.

```python
from escnn2.r2convolution import R2Conv
conv = R2Conv(in_type, out_type, kernel_size=3, learnable_eq=True, L=2, L_out=4)
```

KL loss during training:
```python
irrepmaps = get_irrepsmaps(model)  # filters for IrrepsMapFourierBLact modules
kl_loss, kl_uniform = get_kl_loss(irrepmaps)  # adjacent + uniform baseline
shift_loss = get_shift_loss(irrepmaps)
```

## Gotchas

- **No build system, no tests.** This is a research repo. There's no `setup.py`, `pyproject.toml`, or test suite. Everything runs via `PYTHONPATH=. python experiments/<script>.py`.
- **Experiment scripts expect to run from the `experiments/` directory.** They do `sys.path.append("..")` to import `escnn2` and `networks`. If run from the repo root, imports break.
- **Wandb is required.** All experiment scripts use wandb for logging. The CLI args control wandb project/entity.
- **`benchmarks/` is empty.** The `.py` source files are missing (only `.pyc` bytecode remains). Don't try to run benchmarks.
- **`wignereckart_solver_old.py` is a backup** of the solver before refactoring. Not imported anywhere.
- **`IrrepsMapFourierBL` and `IrrepsMapFourier`** (bottom of `irreps_mapping.py`) are deprecated — use `IrrepsMapFourierBLact`.
- **`prelim=True`** in `kernels_on_point` uses the `PrelimLearnableWignerEckartBasis` (Appendix F.2) instead of the Fourier approach.
- **Group continuity matters.** For finite groups, max bandlimit `L` is capped at `rotation_order // 2` in `IrrepsMapFourierBLact.__init__`.
- **3D groups use Thomson sampling grid** with `identity_grid=True` to stabilise alignment loss. 2D groups use regular grid.
- **Normalise bases** after construction if `normalise_basis=True` (default), to improve numerical stability for learnable equivariance.
