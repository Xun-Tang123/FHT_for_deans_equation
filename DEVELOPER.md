# Developer Guide

This document provides technical details for developers who want to understand, modify, or extend the FHT-Deans codebase.

**Note:** This codebase was refactored from the original research repository using [Claude Code](https://claude.ai/claude-code). The refactoring organized standalone scripts into the `fht_deans` package, removed code duplication, and standardized documentation. Regression tests confirm that all numerical results are identical to the original code.

## Architecture Overview

All functionality lives in the **`src/fht_deans/`** Python package:

- **`core/`** — Shared linear algebra, basis functions, and tree navigation
- **`simulation/`** — Simulation of the discretized Dean-Kawasaki model (with external potential and pairwise potential support)
- **`wavelets/`** — Haar DWT (normalized and whitened variants)
- **`tensors/`** — Tensor network class (WaveletFHT)
- **`algorithms/`** — Density estimation and interpolation algorithms

## Tensor Network Classes

The codebase provides one tensor network class:

| Class | Package location | Description |
|-------|------------------|-------------|
| `WaveletFHT` | `fht_deans.tensors.wavelet_fht` | Wavelet-domain FHT. The primary class used in the paper. Supports Fourier, Legendre, and Hermite bases. Provides `evaluate()`, `evaluate_marginal()`, and `inner_prod()`. |

All classes are re-exported from `fht_deans.tensors`:

```python
from fht_deans.tensors import WaveletFHT
```

## Key Data Structures

### Wavelet-Transformed Data (`y_DWT`)

A dictionary mapping wavelet levels to coefficient arrays:

```python
y_DWT = {
    L:   np.array([batch_size, 2^L]),      # Finest detail coefficients
    L-1: np.array([batch_size, 2^(L-1)]),  # ...
    0:   np.array([batch_size, 1]),        # Coarsest detail
    -1:  np.array([batch_size, 1]),        # Approximation (mean)
}
```

### Tensor Cores (`c`)

A dictionary mapping node tuples to tensor cores:

```python
c = {
    (k, l, 'physical'): np.array([n, r1, r2]),  # Physical node core
    (k, l, 'internal'): np.array([r1, r2, r3]), # Internal node core
}
```

Node indexing:
- `k`: Horizontal index (1-indexed, 1 to 2^max(l,0))
- `l`: Level (-1 = root, 0, 1, ..., L = leaves)
- Node type: 'physical' (has polynomial basis) or 'internal' (pure contraction)

### Rank Dictionary (`r`)

Specifies tensor dimensions for each node:

```python
r = {
    (k, L, 'physical'): [n, rank],           # Leaf: [basis_dim, bond_rank]
    (k, l, 'physical'): [n, rank, rank],     # Mid: [basis_dim, left_rank, right_rank]
    (k, -1, 'physical'): [n, rank],          # Root: [basis_dim, bond_rank]
    (k, l, 'internal'): [rank, rank, rank],  # Internal: [3 bond ranks]
}
```

## Core Algorithms

### 1. Simulation of the Discretized Dean-Kawasaki Model

Location: `fht_deans.simulation.dean_kawasaki`

Finite-volume discretization with an implicit scheme for diffusion:
1. Initialize uniform density Pi = 1 (all ones)
2. Precompute implicit diffusion matrix: `(I - dt/beta * Laplacian)^{-1}`
3. For each time step:
   - Compute stochastic flux using the modified arithmetic mean with a smoothed Heaviside function `H(x) = max(min(1, N*h*x), 0)`, following Kim et al.
   - Modified arithmetic mean: `Pi_tilde_{j+1/2} = 0.5*(Pi_j + Pi_{j+1})*H(h*N*Pi_j)*H(h*N*Pi_{j+1})`
   - Stochastic flux: `F_{s,j+1/2} = sqrt(2*Pi_tilde_{j+1/2} / (h*beta)) * W_j`
   - Optionally add deterministic flux from external potential (V1) and/or pairwise potential (V2), using the Roe scheme
   - Explicit update: `Pi <- Pi + (dt/h)*(F_{j+1/2} - F_{j-1/2})`
   - Implicit solve for diffusion term
   - Verify positivity (raises error if Pi < 0)

### 2. Wavelet Transformation

Location: `fht_deans.wavelets.haar`

Two variants:
- **Normalized**: Haar DWT with normalization to [-0.9, 0.9]. For l = L down to 0: compute detail and approximation coefficients, normalize each level by max absolute value, store weights for inverse.
- **Whitened**: Same as normalized, but additionally subtracts the mean (offset) at each level before normalizing. Returns offsets alongside weights for reconstruction.

### 3. Density Estimation (Sketching)

Location: `fht_deans.algorithms.wavelet_fht_sketch`

Bottom-up sketching-based density estimation:
1. At leaves (l=L): Solve for physical cores using moment matching
2. At internal nodes: Solve for cores using child information
3. Use randomized SVD for rank truncation

### 4. Observable Estimation (Interpolation)

Location: `fht_deans.algorithms.wavelet_fht_interpolation`

Interpolate a target function in the FHT-W ansatz for observable estimation via tensor contraction.

## Tree Navigation

### 3-Tuple Format (Wavelet FHT)

```python
node = (k, l, node_type)  # node_type = 'physical' or 'internal'

# Physical -> Internal (same level)
parent(k, l, 'physical') = (k, l, 'internal')

# Internal -> Physical (parent level)
parent(k, l, 'internal') = ((k + 1) // 2, l - 1, 'physical')
```

## Testing Strategy

- **Unit Tests**: Individual functions (`test_core.py`, `test_wavelets.py`)
- **Integration Tests**: Full pipeline (`test_integration.py`)
- **Regression Tests**: Compare against stored reference data (`test_regression.py`)
- **Validation Tests**: FHT-W vs Monte Carlo comparison (`test_paper_validation.py`)

## Common Development Tasks

### Adding a New Observable

```python
from fht_deans.algorithms import wavelet_fht_sketch_interpolation
from fht_deans.tensors import WaveletFHT

# 1. Define observable in logarithmic coordinates
def observable(s):
    return ...

# 2. Wrap with inverse wavelet transformation
def observable_dwt(y):
    s = idwt_handle(y, weights, L)
    return observable(s)

# 3. Interpolate in FHT-W ansatz
c_obs = wavelet_fht_sketch_interpolation(observable_dwt, L, d, deg, r)

# 4. Observable estimation via tensor contraction
fht_obs = WaveletFHT(d=d, L=L, c=c_obs, deg=deg, basis_type='Legendre')
expectation = fht_obs.inner_prod(c_density)
```

### Regenerating Reference Data

```bash
python tests/generate_reference_data.py
```

## Performance Considerations

- **Memory**: O(batch_size x d) for samples, O(d x n x r^2) for tensor cores
- **Time**: O(batch_size x d x n x r^2) for density estimation
- **Parallelization**: Sample generation and tree-level operations are parallelizable

## File Inventory

### Package Files
- `src/fht_deans/core/` — `linalg.py` (SVD, trim_custom, trimming_custom, einsum), `basis.py` (Fourier, Legendre, Hermite, vector generation, average_fourier), `tree.py` (parent/child/is_root navigation). All shared functions are defined here and imported by algorithm/tensor modules.
- `src/fht_deans/simulation/` — `dean_kawasaki.py` (1D/2D discretized Dean-Kawasaki model simulation with optional external potential and pairwise potential)
- `src/fht_deans/wavelets/` — `haar.py` (normalized and whitened Haar DWT, flatten/unflatten)
- `src/fht_deans/tensors/` — `wavelet_fht.py` (WaveletFHT)
- `src/fht_deans/algorithms/` — `wavelet_fht_sketch.py` (sketching-based density estimation), `wavelet_fht_interpolation.py` (observable interpolation)

### Notebooks
- `notebooks/Sketching_script_deans.ipynb` — Interactive density estimation demonstration
- `notebooks/Plotting_code_dean.ipynb` — Figure generation for the paper

### Scripts
- `run_paper_experiments.py` — Top-level script to reproduce all paper experiments (simulation, sketching, interpolation, figure generation)
- `scripts/generate_data.py` — Generate Dean-Kawasaki simulation data
- `scripts/run_sketching.py` — Run FHT-W density estimation on simulation data
- `scripts/generate_figures.py` — Generate paper figures from computed tensor cores

### Test Files
- `tests/test_*.py` — Test suite (88 tests)
- `tests/generate_reference_data.py` — Script to regenerate reference data for regression tests
- `tests/reference_data/` — Stored reference outputs

