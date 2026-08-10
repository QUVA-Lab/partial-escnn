# Partial-escnn: Learnable Equivariance in Steerable CNNs

This project implements a probabilistic approach to learning the degree of equivariance in steerable CNNs, extending the [escnn](https://github.com/QUVA-Lab/escnn) library. Based on the ICML 2024 paper [A Probabilistic Approach to Learning the Degree of Equivariance in Steerable CNNs](https://arxiv.org/abs/2406.03946).

## Core Concept

The degree of equivariance is learned in the Fourier space as a function of Fourier coefficients, allowing layer-wise learnable `(R^n, +) ⋊ H` equivariance where H ≤ O(n) can be learned.

## Project Structure

```
partial-escnn/
├── escnn2/                 # Core extensions overriding escnn
│   ├── kernels/
│   │   ├── fouriernonliniearity.py    # Fourier-based softmax normalisation
│   │   ├── irreps_mapping.py          # Learnable irrep mappings (IrrepsMapFourierBLact)
│   │   └── wignereckart_solver.py     # Learnable Wigner-Eckart bases
│   ├── gspaces/            # Extended G-space definitions
│   ├── r2convolution.py    # R2 convolution layers
│   ├── r3convolution.py    # R3 convolution layers
│   ├── rd_convolution.py   # R^d convolution layers
│   ├── learnable_basis.py  # Learnable basis construction
│   └── linear.py           # Linear layers
├── networks/               # Network architectures
│   └── networks.py
├── experiments/            # Training scripts and experiments
│   ├── double_mnist.py     # MNIST rotation experiment
│   ├── medical_mnist2d.py  # Medical imaging experiment
│   └── vector_mlp.py       # Vector MLP experiments
└── data/                   # Data loaders
```

## Key Implementation Files

### Core Learnable Equivariance
- **`escnn2/kernels/irreps_mapping.py`**: `IrrepsMapFourierBLact` - Main class for learnable irrep mappings using Fourier coefficients. Uses band-limited Fourier transform to parameterise likelihood distributions over transformation groups.
- **`escnn2/kernels/fouriernonliniearity.py`**: `FTSoftmaxNormalisation`, `InvFourier` - Fourier-based normalisation and inverse transform for sampling group likelihoods.
- **`escnn2/kernels/wignereckart_solver.py`**: `LearnableWignerEckartBasis`, `LearnableRestrictedWignerEckartBasis` - Kernel bases with learnable equivariance using Wigner-Eckart theorem.

### Architecture
- **`escnn2/learnable_basis.py`**: Constructs learnable basis for steerable layers.
- **`escnn2/r2convolution.py`, `r3convolution.py`, `rd_convolution.py`**: Convolution layers supporting learnable equivariance.

## How It Works

1. **Fourier Parameterisation**: Each layer maintains learnable Fourier coefficients (`fts_in`) representing an unnormalised likelihood over the group.

2. **Softmax Normalisation**: `FTSoftmaxNormalisation` applies Fourier-domain softmax to ensure valid probability distribution.

3. **Irrep Mapping**: `IrrepsMapFourierBLact` computes equivariant kernel constraints modified by the learned likelihood, breaking equivariance for specific group parts.

4. **KL Regularisation**: Layers can be regularised via KL-divergence to maintain interpretable equivariance degrees.

## Environment

- **Python**: ≥ 3.10
- **Virtual environment**: `/home/larsve/projects/thesis_venv`
- **Dependencies**: `torch`, `escnn`

## Running Experiments

Example training script structure (see `experiments/double_mnist.py`):
```python
from escnn2.kernels.irreps_mapping import IrrepsMapFourierBLact
from escnn2.kernels.wignereckart_solver import LearnableWignerEckartBasis

# Define layer with shared equivariance via layer_id
mapping_kwargs = {"L": 2, "L_out": 2}  # Band-limit levels
basis = LearnableWignerEckartBasis._generator(
    basis=steerable_basis,
    psi_in=in_irrep,
    psi_out=out_irrep,
    layer_id=0,  # Shared equivariance across layers with same ID
    mapping_kwargs=mapping_kwargs
)
```

## Testing Equivariance

Use `check_equivariance()` method on Fourier non-linearities to verify equivariance properties:
```python
from escnn2.kernels.fouriernonliniearity import FTSoftmaxNormalisation

layer = FTSoftmaxNormalisation(...)
errors = layer.check_equivariance(atol=1e-5, rtol=2e-2)
```

## Important Notes

- **Layer ID Sharing**: Layers with the same `layer_id` share the degree of equivariance (Fourier coefficients are tied).
- **Band-limitation**: `L` and `L_out` control the frequency range of learnable likelihood. Higher values allow more complex equivariance patterns but increase parameters.
- **Group Support**: Works with SO2, O2, SO3, O3, cyclic and dihedral groups.
- **Caching**: `IrrepsMapFourierBLact` instances are cached by `(layer_id, group, L)` key - reuse across layers with same parameters.

## GPU Performance

### Known Issues
- **Small matrix operations**: `coeff()` and `sample_harmonics()` in `wignereckart_solver.py` perform many small matrix operations that are inefficient on GPU.
- **Cache invalidation**: Caches are invalidated after every backward pass, forcing recomputation.

### Optimizations Applied
See `OPTIMIZATION_README.md` for detailed documentation on GPU performance optimizations:
- **Per-forward-pass caching**: Coefficients cached within a single forward pass
- **Batched computations**: Fourier transforms batched for better GPU utilization
- **Improved cache invalidation**: Only invalidated when parameters actually change

### Testing Optimizations
```bash
cd experiments
python3 test_optimizations.py      # Correctness tests
python3 benchmark_gpu.py           # Performance benchmark
```

Expected speedup: 1.5-3x depending on model size (see `OPTIMIZATION_README.md` for details).

## Visualization

Likelihood distributions can be visualised using `get_distribution()`:
```python
f, elements, sphere_data = irrepmap.get_distribution(n=100, sphere=True)
```

## Related Resources

- Original escnn library: https://github.com/QUVA-Lab/escnn
- Paper: https://arxiv.org/abs/2406.03946
