# AGENTS.md

Research code (uncleaned WIP, per README) implementing the ICML 2024 paper
"A Probabilistic Approach to Learning the Degree of Equivariance in Steerable CNNs"
(https://arxiv.org/abs/2406.03946). It extends the installed `escnn` library with a
learnable degree of equivariance, parameterised as a Fourier-coefficient likelihood
distribution over the group.

## Environment

- Use the venv at `/home/larsve/projects/thesis_venv` (NOT on PATH):
  `/home/larsve/projects/thesis_venv/bin/python ...`
- Verified: Python 3.12, torch 2.5.1+cu124, escnn 1.0.11 (site-packages install —
  `escnn2/` here is a separate package that imports and overrides escnn, not a fork).
- No requirements.txt / setup.py / pyproject.toml, no lint/typecheck config, no CI.
- GPUs are available (`nvidia-smi`); some test scripts hardcode `.to("cuda")`.

## Layout

- `escnn2/` — the library. Key files:
  - `kernels/irreps_mapping.py` — `IrrepsMapFourierBLact`: learnable per-layer
    likelihood over the group; maps basis-irrep × CG-irrep pairs to kernel coeffs.
  - `kernels/fouriernonliniearity.py` — (misspelled, do not rename) Fourier-domain
    softmax normalisation (`FTSoftmaxNormalisation`) and `InvFourier`.
  - `kernels/wignereckart_solver.py` — `LearnableWignerEckartBasis` /
    `LearnableRestictedWignerEckartBasis` (typo in public name, used as-is).
  - `r2convolution.py` / `r3convolution.py` / `rd_convolution.py` — drop-in
    replacements for escnn convs; `learnable_eq=True` switches from escnn's
    `BlocksBasisExpansion` to `BlocksBasisSampler` (`basissampler_*.py`).
  - `gspaces/`, `linear.py`, `implicit_kernels/`.
- `networks/` — model definitions (`networks.py`, `networks_cnn.py`) built on escnn2.
- `experiments/` — training/eval scripts (entrypoints: `double_mnist.py`,
  `medical_mnist2d.py`, `angle_mnist.py`, `vector_mlp.py`, `eval_model.py`).
- `data/` — dataset loaders; MNIST expected at `data/MNIST/{train,test}` relative to
  CWD. `retrieve_results/` — wandb result-collection scripts. `benchmarks/` is empty.

## Running

- No pytest suite. Verification = standalone scripts, e.g.:
  - `cd experiments && /home/larsve/projects/thesis_venv/bin/python 2dtest.py`
    (smoke-test of learnable R2Conv fwd/bwd; needs CUDA)
  - `cnn_test.py` uses escnn's `check_equivariance()` on learnable convs.
- Experiment scripts are meant to run with CWD = `experiments/`: they do
  `sys.path.append("..")` and reference `data/MNIST/...` relatively. Running them
  from the repo root breaks both imports and data paths.
- `experiments/run_experiments.py` is a thin wrapper:
  `python vector_mlp.py <line from hparams_vector.txt>`.
- Training scripts use wandb (`experiments/wandb/` is gitignored local state) and
  argparse CLIs — check `add_argument` blocks at the bottom of each script.

## Non-obvious behavior / gotchas

- `layer_id` controls sharing of the equivariance degree: conv layers with the same
  `layer_id` share one `IrrepsMapFourierBLact` (cached in `_cached_instances` via
  `_generator`). `layer_id=None` auto-assigns an incrementing id per conv
  (`_RdConv._layer_ids` class-level set — ids persist across model instances in the
  same process).
- `IrrepsMapFourierBLact` caches its normalised Fourier transform and only recomputes
  after backprop, via a global grad-hook flag `set_grad_flag.recompute_ft` in
  `irreps_mapping.py`. Be careful when instantiating multiple models/optimizers in
  one process.
- KL regularisation between consecutive layers' distributions and the shift
  (alignment) loss live in `experiments/util.py` (`get_kl_loss`, `get_shift_loss`,
  `get_irrepsmaps`); `kl_divergence` itself is on `IrrepsMapFourierBLact`.
- Class/module names with typos are part of the API used across the repo:
  `fouriernonliniearity`, `LearnableRestictedWignerEckartBasis`,
  `FTSoftmaxNormalisation`. Don't "fix" them without updating all call sites.
- `wignereckart_solver_old.py` and the deprecated classes in `irreps_mapping.py`
  (`IrrepsMapFourierBL`, `IrrepsMapFourier`, `IrrepsMap`) are kept for reference;
  new work should use `IrrepsMapFourierBLact`.
- README says escnn's repo is `github.com/escnn/escnn`; the upstream is actually
  `github.com/QUVA-Lab/escnn` (same project, redirected).
