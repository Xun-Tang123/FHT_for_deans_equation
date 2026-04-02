# FHT-Deans: Functional Hierarchical Tensor for Dean-Kawasaki Models

[![Tests](https://github.com/Xun-Tang123/FHT_for_deans_equation/actions/workflows/test.yml/badge.svg)](https://github.com/Xun-Tang123/FHT_for_deans_equation/actions/workflows/test.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![SISC](https://img.shields.io/badge/SISC-Reproducibility-green.svg)](https://www.siam.org/publications/journals/siam-journal-on-scientific-computing-sisc)

This repository contains the reference implementation for the paper:

> **Solving the Fokker-Planck equation of discretized Dean-Kawasaki models with functional hierarchical tensor**
>
> Xun Tang, Lexing Ying
>
> arXiv:2503.22816, 2025. [[Paper]](https://arxiv.org/abs/2503.22816)

## Code Quality Note

This repository was refactored from the original research codebase using [Claude Code](https://claude.ai/claude-code). The refactoring consolidated duplicated functions into the `fht_deans` package, replaced inline definitions with package imports, and standardized documentation. All numerical results have been verified to remain identical to the original code through regression tests.

## Overview

This repository develops functional tensor networks for parameterizing high-dimensional functions. The current application is a wavelet-based functional hierarchical tensor (FHT-W) ansatz for the Fokker-Planck equation associated with discretized Dean-Kawasaki models. The Dean-Kawasaki model describes density fluctuations of interacting particle systems, and it is a highly singular stochastic partial differential equation (SPDE).

The current implementation is organized around a binary-tree tensor-network structure. The main development goal now is to generalize that machinery into a functional tensor network over arbitrary trees, while preserving the current binary path as the regression anchor wherever the two models overlap.

### Current development direction

If you are reading this repository to modify the tensor-network code, there are two layers to keep separate:

- **Current paper implementation**: the binary-tree FHT-W code used for the published numerical results.
- **Current migration target**: a functional tensor-network implementation for arbitrary trees, intended as a general parameterization framework for high-dimensional functions.

That migration is not localized to a single file. It touches:

- `src/fht_deans/core/tree.py` for tree topology and traversal assumptions
- `src/fht_deans/tensors/wavelet_fht.py` for tensor-core layout and message passing
- `src/fht_deans/algorithms/wavelet_fht_sketch.py` and `src/fht_deans/algorithms/wavelet_fht_interpolation.py` for tensor construction logic
- `src/fht_deans/wavelets/haar.py` for the boundary between generic tree structure and the current dyadic wavelet hierarchy
- `tests/` for the binary regression anchor and future arbitrary-tree fixtures

### Key Features

- **High-dimensional density estimation**: Efficiently represents probability densities in dimensions up to d=64
- **Wavelet-based compression**: Uses wavelet transformation to improve the low-rankness of the joint density
- **Sketching-based density estimation**: Uses randomized linear algebra for scalable tensor decomposition
- **Observable estimation**: Computes expectations of observables (correlation matrix, entropy) via tensor contraction

### Method Summary

1. **Discretize** the Dean-Kawasaki model via finite-volume discretization to obtain an SDE
2. **Simulate** sample trajectories of the SDE with an implicit scheme for diffusion
3. **Transform** samples via logarithmic transformation (mapping the probability simplex to Euclidean space)
4. **Apply wavelet transformation** to improve low-rankness of the joint density
5. **Estimate the density** using the FHT-W ansatz with a sketching-based procedure
6. **Estimate observables** by interpolating functions in the FHT-W ansatz and performing tensor contraction

## Installation

### Requirements

- Python 3.9 or higher
- NumPy, SciPy, scikit-learn
- opt-einsum (for optimized tensor contractions)

### Option 1: Install as Package (Recommended)

```bash
git clone https://github.com/Xun-Tang123/FHT_for_deans_equation.git
cd FHT_for_deans_equation

# Create virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install in development mode
pip install -e .
```

## Getting Started

There are two ways to get up and running:

### Option A: Local Install

```bash
git clone https://github.com/Xun-Tang123/FHT_for_deans_equation.git
cd FHT_for_deans_equation
pip install -e ".[dev]"
python -m pytest tests/ -v
```

### Option B: Docker

```bash
docker build -t fht-deans .
docker run -p 8888:8888 fht-deans
```

This starts a Jupyter server. Open the URL printed in the terminal, then run the notebooks in order:

1. `notebooks/Sketching_script_deans.ipynb` — density estimation via FHT-W sketching
2. `notebooks/Plotting_code_dean.ipynb` — generate the paper figures

## Quick Start

### Reproduce All Paper Results

```bash
# Full reproduction (may take several hours)
./reproduce.sh

# Quick validation (reduced parameters, ~10 minutes)
./reproduce.sh --quick

# Using Python scripts instead of notebooks
./reproduce.sh --scripts
```

### Run Tests

```bash
# All tests
python -m pytest tests/ -v

# Paper validation tests (FHT-W vs Monte Carlo comparison)
python -m pytest tests/test_paper_validation.py -v

# Quick unit tests only
python -m pytest tests/test_core.py tests/test_wavelets.py -v
```

### Basic Usage Example

```python
from fht_deans.simulation import simulate_dean_kawasaki_1d, samples_to_log_coordinates
from fht_deans.wavelets import normalized_DWT_transform_haar
from fht_deans.algorithms import wavelet_FHT_sketch
from fht_deans.tensors import WaveletFHT

# 1. Simulate the discretized Dean-Kawasaki model
d = 32  # dimension
P = simulate_dean_kawasaki_1d(d=d, batch_size=1000, T=0.5, beta=0.05, seed=42)

# 2. Apply logarithmic transformation
s = samples_to_log_coordinates(P)

# 3. Apply wavelet transformation
L = 4  # wavelet levels (d = 2^(L+1))
y_DWT, weights = normalized_DWT_transform_haar(s, L)

# 4. Perform density estimation with FHT-W ansatz
deg, rank = 10, 8
c = wavelet_FHT_sketch(y_DWT, d, L, deg, r=rank, basis_type='Legendre')

# 5. Create FHT-W object for evaluation
fht = WaveletFHT(d=d, L=L, c=c, deg=deg, basis_type='Legendre')

# 6. Evaluate density at test points
density_values = fht.evaluate(y_DWT_test)
```

## Repository Structure

The repository has five surfaces with different roles:

| Path | Role | Read this when |
|------|------|----------------|
| `src/fht_deans/` | Main Python package | You are changing algorithms, tensor code, simulation, or wavelet code |
| `tests/` | Regression, unit, integration, and doc-site tests | You are checking what behavior is already locked in |
| `docs/` | HTML doc-site source | You want a readable map of the code and current migration context |
| `docs/development/phases/P0001/` | Phase packet for arbitrary-tree migration | You are working on the binary-tree to arbitrary-tree generalization |
| `STATUS.md`, `BACKLOG.md`, `BACKLOG_INDEX.md` | Local planning surfaces | You want the active route rather than only raw source layout |

### Package map

| Path | Role |
|------|------|
| `src/fht_deans/core/linalg.py` | low-level contractions, SVD, and rank trimming |
| `src/fht_deans/core/basis.py` | Fourier, Legendre, Hermite basis functions and vector generators |
| `src/fht_deans/core/tree.py` | current binary tree navigation helpers; first migration boundary for arbitrary-tree work |
| `src/fht_deans/simulation/dean_kawasaki.py` | 1D and 2D Dean-Kawasaki simulation |
| `src/fht_deans/wavelets/haar.py` | Haar DWT and inverse transforms; current dyadic hierarchy boundary |
| `src/fht_deans/tensors/wavelet_fht.py` | `WaveletFHT` evaluation, marginals, and contractions; second migration boundary |
| `src/fht_deans/algorithms/wavelet_fht_sketch.py` | sketching-based tensor construction |
| `src/fht_deans/algorithms/wavelet_fht_interpolation.py` | interpolation-based tensor construction |

### Support files and workflows

| Path | Role |
|------|------|
| `README.md` | public overview and repo map |
| `DEVELOPER.md` | lower-level developer notes and data-structure summary |
| `docs/index.md` | human front door for the HTML doc-site |
| `docs/reference/source-tree.md` | concise source-tree reference |
| `scripts/build_docs.sh` | build the HTML and XML doc-site |
| `reproduce.sh` | reproduce the paper workflow |
| `run_paper_experiments.py` | top-level experiment runner |
| `notebooks/` | interactive paper workflow and figure generation |
| `Data_deposit_script/` | finite-volume data-generation notebooks and saved data |

### If the target is arbitrary-tree support

Read in this order:

1. `STATUS.md`
2. `BACKLOG.md`
3. `docs/development/phases/P0001/design.md`
4. `docs/binary-tree-model.md`
5. `src/fht_deans/core/tree.py`
6. `src/fht_deans/tensors/wavelet_fht.py`
7. `src/fht_deans/algorithms/wavelet_fht_sketch.py`
8. `src/fht_deans/algorithms/wavelet_fht_interpolation.py`
9. `src/fht_deans/wavelets/haar.py`
10. `tests/test_core.py`, `tests/test_wavelet_fht.py`, `tests/test_integration.py`

## Experimental Parameters

Parameters from Table 1 of the paper:

| Experiment | d | L | β | Samples | Time Steps | δt |
|------------|---|---|------|---------|------------|--------|
| 1D DK (no potential) | 64 | 5 | 0.05 | 6,000 | 1,000 | 0.005 |
| 1D DK (with potential) | 64 | 5 | 0.05 | 6,000 | 1,000 | 0.0002 |
| 2D DK (no potential) | 64 | 5 | 0.05 | 12,000 | 1,000 | 0.001 |
| 2D DK (with potential) | 64 | 5 | 0.05 | 12,000 | 1,000 | 0.0002 |

FHT-W parameters: deg=25 (1D) or deg=15 (2D), rank=15-20

## Validation Results

The FHT-W ansatz achieves the following accuracy on correlation matrix estimation:

| Model | Max Error | Mean Error |
|-------|-----------|------------|
| 1D Dean-Kawasaki (d=32) | ~0.09 | ~0.02 |
| 2D Dean-Kawasaki (4×4) | ~0.27 | ~0.07 |

These results are computed by comparing FHT-W approximated correlations against Monte Carlo ground truth. See `tests/test_paper_validation.py` for details.

## API Reference

### Simulation Module

```python
from fht_deans.simulation import simulate_dean_kawasaki_1d, simulate_dean_kawasaki_2d

# 1D simulation
P = simulate_dean_kawasaki_1d(
    d=64,           # Grid dimension
    batch_size=1000, # Number of samples
    T=1.0,          # Final time
    dt=0.005,       # Time step
    beta=0.05,      # Inverse temperature
    N=1000,         # Number of interacting particles
    seed=42         # Random seed (optional)
)
# Returns: P with shape (batch_size, d), density values

# 1D simulation with external potential and pairwise potential
P = simulate_dean_kawasaki_1d(
    d=64, batch_size=1000, T=1.0, dt=0.005, beta=0.05,
    external_potential=V_grad,      # shape (d,), gradient of external potential V1
    interaction_matrix=W_matrix,    # shape (d, d), pairwise potential V2 convolution
)

# 2D simulation
P = simulate_dean_kawasaki_2d(
    n=8,            # Grid is n×n
    batch_size=1000,
    T=1.0,
    dt=0.001,
    beta=0.05,
    N=1000          # Number of interacting particles
)
# Returns: P with shape (batch_size, n, n)

# 2D simulation with external potential and pairwise potential
P = simulate_dean_kawasaki_2d(
    n=8, batch_size=1000, T=1.0, dt=0.001, beta=0.05,
    external_potential_x=Vx_grad,   # shape (n,), gradient of V1 along x-axis
    external_potential_y=Vy_grad,   # shape (n,), gradient of V1 along y-axis
    interaction_matrix=W_matrix,    # shape (n, n), pairwise potential V2 convolution
)
```

### Wavelet Transformation Module

```python
from fht_deans.wavelets import (
    normalized_DWT_transform_haar, inverse_normalized_DWT_transform_haar,
    whitened_DWT_transform_haar, inverse_whitened_DWT_transform_haar,
)

# Forward wavelet transformation (normalized)
y_DWT, weights = normalized_DWT_transform_haar(s, L)
# y_DWT: dict with keys L, L-1, ..., 0, -1
# weights: normalization weights for inverse

# Inverse wavelet transformation (normalized)
s_recovered = inverse_normalized_DWT_transform_haar(y_DWT, weights, L)

# Forward wavelet transformation (whitened — subtracts mean before normalizing)
y_DWT, weights, offsets = whitened_DWT_transform_haar(s, L)

# Inverse wavelet transformation (whitened)
s_recovered = inverse_whitened_DWT_transform_haar(y_DWT, weights, offsets, L)
```

### FHT-W Density Estimation and Observable Estimation

```python
from fht_deans.algorithms import wavelet_FHT_sketch, wavelet_fht_sketch_interpolation
from fht_deans.tensors import WaveletFHT

# Density estimation with FHT-W ansatz
c = wavelet_FHT_sketch(
    y_DWT,              # Wavelet-transformed samples
    d, L, deg,          # Dimension, levels, polynomial degree
    r=rank,             # Tensor rank (int or dict)
    basis_type='Legendre'
)

# Create FHT-W object for evaluation
fht = WaveletFHT(d=d, L=L, c=c, deg=deg, basis_type='Legendre')

# Evaluate density
values = fht.evaluate(y_DWT_test)

# Observable estimation via interpolation and tensor contraction
c_observable = wavelet_fht_sketch_interpolation(observable_func, L, d, deg, r)
fht_obs = WaveletFHT(d=d, L=L, c=c_observable, deg=deg, basis_type='Legendre')
expectation = fht_obs.inner_prod(c)
```

## Troubleshooting

### Common Issues

1. **Import errors**: Ensure you've installed the package with `pip install -e .` or added the repository root to your Python path.

2. **Memory errors**: Reduce `batch_size` or use smaller `d`. The memory usage scales as O(batch_size × d).

3. **Numerical warnings**: The `RuntimeWarning: invalid value encountered in sqrt` from density estimation is benign and occurs when computing statistics on small batches.

4. **Slow performance**: The correlation matrix estimation in validation tests is O(d²) in the number of interpolation calls. Use smaller `d` for quick tests.

## Citation

If you use this code in your research, please cite:

```bibtex
@article{tang2025fht_deans,
  title={Solving the Fokker-Planck equation of discretized Dean-Kawasaki
         models with functional hierarchical tensor},
  author={Tang, Xun and Ying, Lexing},
  journal={arXiv preprint arXiv:2503.22816},
  year={2025},
  doi={10.48550/arXiv.2503.22816}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.


## Contact

For bug reports and feature requests, please open an issue on GitHub.
