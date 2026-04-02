#!/usr/bin/env python3
"""
=============================================================================
Paper Validation Script: FHT-W for Dean-Kawasaki Equations
=============================================================================

This script reproduces the main numerical experiments from the paper:

    "Solving the Fokker-Planck equation of discretized Dean-Kawasaki models
     with functional hierarchical tensors"

    Xun Tang, Lexing Ying
    arXiv:2503.22816, 2025

The key validation is comparing:
    - FHT-W approximated two-point correlation (learned from density tensor)
    - Monte Carlo two-point correlation (direct sample average)

Usage:
    python run_paper_experiments.py              # Run all experiments
    python run_paper_experiments.py --quick      # Quick test with small parameters
    python run_paper_experiments.py --1d-only    # Run only 1D experiments
    python run_paper_experiments.py --2d-only    # Run only 2D experiments

Expected runtime:
    --quick:   ~5-10 minutes
    --1d-only: ~30-60 minutes
    --2d-only: ~1-2 hours
    full:      ~2-4 hours

=============================================================================
"""

import numpy as np
import os
import argparse
from datetime import datetime

# Import simulation module
# This contains the Dean-Kawasaki SDE sampler that generates density samples
# on the probability simplex using a Roe scheme with implicit diffusion
from fht_deans.simulation.dean_kawasaki import (
    simulate_dean_kawasaki_1d,
    simulate_dean_kawasaki_2d,
    samples_to_log_coordinates,
)

# Import wavelet module
# The Haar wavelet transform maps the log-coordinates to a hierarchical
# representation that has better low-rank structure for tensor approximation
from fht_deans.wavelets.haar import (
    normalized_DWT_transform_haar,
    inverse_normalized_DWT_transform_haar,
    custom_flatten,
    custom_unflatten,
)

# Import FHT-W modules
# - wavelet_FHT_sketch: learns the density tensor from samples
# - wavelet_FHT_interpolation: interpolates observable functions for expectation computation
# - WaveletFHT: evaluates the tensor and computes inner products
from fht_deans.algorithms.wavelet_fht_sketch import wavelet_FHT_sketch
from fht_deans.algorithms.wavelet_fht_interpolation import wavelet_fht_sketch_interpolation
from fht_deans.tensors.wavelet_fht import WaveletFHT


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def build_rank_dictionary(L, deg, rank):
    """
    Build the rank dictionary that specifies tensor dimensions for each node.

    The FHT-W uses a binary tree structure where each node has a tensor core.
    The rank dictionary specifies the dimensions of these cores.

    Parameters
    ----------
    L : int
        Number of wavelet levels. The dimension d = 2^(L+1).
    deg : int
        Polynomial degree for the Legendre basis.
    rank : int
        Bond dimension (rank) for the tensor decomposition.
        Higher rank = more accurate but more expensive.

    Returns
    -------
    r : dict
        Dictionary mapping node tuples (k, l, node_type) to dimension lists.

    Node indexing:
        - k: horizontal index (1-based), ranges from 1 to 2^max(l,0)
        - l: level, ranges from -1 (root) to L (leaves)
        - node_type: 'physical' (has polynomial basis) or 'internal' (pure contraction)

    Dimension lists:
        - Leaf physical nodes: [n, rank] where n = deg + 1
        - Middle physical nodes: [n, rank, rank]
        - Root physical node: [n, rank]
        - Internal nodes: [rank, rank, rank]
    """
    n = deg + 1  # Number of Legendre basis functions (degree 0 to deg)

    r = {}
    for l in range(-1, L + 1):
        # Number of nodes at level l
        num_nodes = 2 ** max(l, 0)

        for k in range(1, num_nodes + 1):
            for node_type in ['internal', 'physical']:
                node = (k, l, node_type)

                if node_type == 'physical':
                    # Physical nodes have a polynomial basis dimension
                    if l == L or l == -1:
                        # Leaf (l=L) or root (l=-1): only one bond
                        r[node] = [n, rank]
                    else:
                        # Middle levels: two bonds (left and right children)
                        r[node] = [n, rank, rank]

                elif node_type == 'internal':
                    # Internal nodes only exist at middle levels
                    if l not in [L, -1]:
                        # Three bonds: parent, left child, right child
                        r[node] = [rank, rank, rank]

    return r


def idwt_handle(y_flat, weights, L):
    """
    Inverse Discrete Wavelet Transform helper.

    This function converts from wavelet coordinates (y) back to
    log-coordinates (s). It's needed when evaluating observables
    that are defined in terms of the original coordinates.

    Parameters
    ----------
    y_flat : np.ndarray
        Flattened wavelet coefficients, shape (batch_size, d)
    weights : dict
        Normalization weights from the forward DWT
    L : int
        Number of wavelet levels

    Returns
    -------
    s : np.ndarray
        Log-coordinates, shape (batch_size, d)
    """
    # Convert flat array back to dictionary format
    y_DWT_dict = custom_unflatten(y_flat, L)

    # Apply inverse DWT
    s = inverse_normalized_DWT_transform_haar(y_DWT_dict, weights, L)

    return s


def compute_correlation_mc(s, col1, col2):
    """
    Compute two-point correlation using Monte Carlo (direct sample average).

    The two-point correlation measures how fluctuations at position col1
    are correlated with fluctuations at position col2.

    For the Dean-Kawasaki model, we compute correlation of the DENSITY
    (not the log-coordinates), so we need to transform back:
        P_i = exp(s_i) / sum_j exp(s_j)

    Parameters
    ----------
    s : np.ndarray
        Log-coordinates, shape (batch_size, d)
    col1, col2 : int
        Column indices for correlation computation

    Returns
    -------
    correlation : float
        Pearson correlation coefficient between P_col1 and P_col2
    """
    # Convert log-coordinates to density
    # P_i = exp(s_i) / sum_j exp(s_j)  (softmax)
    exp_s = np.exp(s)
    P = exp_s / np.sum(exp_s, axis=1, keepdims=True)

    # Extract the two columns
    P1 = P[:, col1]
    P2 = P[:, col2]

    # Compute means
    mean1 = np.mean(P1)
    mean2 = np.mean(P2)

    # Compute covariance and variances
    cov = np.mean((P1 - mean1) * (P2 - mean2))
    var1 = np.mean((P1 - mean1) ** 2)
    var2 = np.mean((P2 - mean2) ** 2)

    # Correlation = cov / sqrt(var1 * var2)
    if var1 > 0 and var2 > 0:
        correlation = cov / np.sqrt(var1 * var2)
    else:
        correlation = 0.0

    return correlation


def compute_correlation_fht(c_density, weights, L, d, deg, r, col1, col2, s_samples, seed=42):
    """
    Compute two-point correlation using FHT-W (tensor approximation).

    This is the key function that demonstrates the FHT-W method for
    computing observables. The steps are:

    1. Define the observable function (covariance between P_col1 and P_col2)
    2. Interpolate this function in the FHT format
    3. Compute the expectation by taking inner product with density tensor

    Parameters
    ----------
    c_density : dict
        Tensor cores representing the learned density
    weights : dict
        DWT normalization weights
    L : int
        Number of wavelet levels
    d : int
        Dimension
    deg : int
        Polynomial degree
    r : dict
        Rank dictionary
    col1, col2 : int
        Column indices for correlation
    s_samples : np.ndarray
        Original samples (for computing means)
    seed : int
        Random seed for interpolation

    Returns
    -------
    correlation : float
        FHT-W approximated correlation
    """
    # Step 1: Compute means from samples (needed to define covariance)
    # We use sample means because we're computing Cov(P_i, P_j) = E[P_i P_j] - E[P_i]E[P_j]
    exp_s = np.exp(s_samples)
    P_samples = exp_s / np.sum(exp_s, axis=1, keepdims=True)
    mean1 = np.mean(P_samples[:, col1])
    mean2 = np.mean(P_samples[:, col2])

    # Step 2: Define observable functions
    # These functions take log-coordinates s and return the observable value

    # Covariance function: (P_col1 - mean1) * (P_col2 - mean2)
    def fun_cov(s):
        exp_s = np.exp(s)
        P = exp_s / np.sum(exp_s, axis=1, keepdims=True)
        return (P[:, col1] - mean1) * (P[:, col2] - mean2)

    # Variance functions (for normalization)
    def fun_var1(s):
        exp_s = np.exp(s)
        P = exp_s / np.sum(exp_s, axis=1, keepdims=True)
        return (P[:, col1] - mean1) ** 2

    def fun_var2(s):
        exp_s = np.exp(s)
        P = exp_s / np.sum(exp_s, axis=1, keepdims=True)
        return (P[:, col2] - mean2) ** 2

    # Step 3: Wrap observables to work with DWT coordinates
    # The FHT works in wavelet coordinates, so we need to apply inverse DWT first
    fun_cov_dwt = lambda y: fun_cov(idwt_handle(y, weights, L))
    fun_var1_dwt = lambda y: fun_var1(idwt_handle(y, weights, L))
    fun_var2_dwt = lambda y: fun_var2(idwt_handle(y, weights, L))

    # Step 4: Interpolate each observable function in FHT format
    # This creates tensor cores c_obs such that FHT(y; c_obs) ≈ observable(y)
    c_cov = wavelet_fht_sketch_interpolation(
        fun_cov_dwt, L, d, deg, r, s=r,
        debug=False, basis_type='Legendre', seed=seed
    )
    c_var1 = wavelet_fht_sketch_interpolation(
        fun_var1_dwt, L, d, deg, r, s=r,
        debug=False, basis_type='Legendre', seed=seed
    )
    c_var2 = wavelet_fht_sketch_interpolation(
        fun_var2_dwt, L, d, deg, r, s=r,
        debug=False, basis_type='Legendre', seed=seed
    )

    # Step 5: Create FHT objects for each observable
    fht_cov = WaveletFHT(d=d, L=L, c=c_cov, deg=deg, basis_type='Legendre')
    fht_var1 = WaveletFHT(d=d, L=L, c=c_var1, deg=deg, basis_type='Legendre')
    fht_var2 = WaveletFHT(d=d, L=L, c=c_var2, deg=deg, basis_type='Legendre')

    # Step 6: Compute expectations via inner product
    # E[observable] = <c_observable, c_density>
    # This works because the FHT represents a density, and inner product
    # integrates the observable against the density
    E_cov = fht_cov.inner_prod(c_density)
    E_var1 = fht_var1.inner_prod(c_density)
    E_var2 = fht_var2.inner_prod(c_density)

    # Step 7: Compute correlation = E[cov] / sqrt(E[var1] * E[var2])
    if E_var1 > 0 and E_var2 > 0:
        correlation = E_cov / np.sqrt(E_var1 * E_var2)
    else:
        correlation = 0.0

    return correlation


# =============================================================================
# MAIN EXPERIMENT FUNCTIONS
# =============================================================================

def run_1d_experiment(d=64, L=5, deg=25, rank=15, batch_size=6000,
                      T=1.0, dt=0.005, beta=0.05, seed=42,
                      with_potential=False, verbose=True):
    """
    Run 1D Dean-Kawasaki experiment.

    This function:
    1. Generates Dean-Kawasaki samples (SDE simulation)
    2. Transforms to log-coordinates and applies DWT
    3. Learns the density tensor using FHT-W sketching
    4. Computes two-point correlation using both MC and FHT-W
    5. Reports the comparison

    Parameters
    ----------
    d : int
        Grid dimension (number of cells). Must be 2^(L+1).
    L : int
        Number of wavelet levels.
    deg : int
        Polynomial degree for Legendre basis.
        Higher = more accurate but more expensive.
    rank : int
        Tensor rank (bond dimension).
        Higher = more accurate but more expensive.
    batch_size : int
        Number of Monte Carlo samples.
    T : float
        Final simulation time.
    dt : float
        Time step for SDE simulation.
    beta : float
        Inverse temperature (controls noise strength).
    seed : int
        Random seed for reproducibility.
    with_potential : bool
        If True, use smaller dt (potential case is stiffer).
    verbose : bool
        Print progress information.

    Returns
    -------
    results : dict
        Dictionary containing:
        - 'true_correlation': MC correlation array (d,)
        - 'sketch_correlation': FHT-W correlation array (d,)
        - 'max_error': Maximum absolute error
        - 'mean_error': Mean absolute error
    """

    # Adjust dt for potential case (stiffer dynamics)
    if with_potential:
        dt = 0.0002

    experiment_name = "1D Dean-Kawasaki " + ("with" if with_potential else "without") + " potential"

    if verbose:
        print("=" * 70)
        print(f"Experiment: {experiment_name}")
        print("=" * 70)
        print(f"Parameters:")
        print(f"  Dimension d = {d}")
        print(f"  Wavelet levels L = {L}")
        print(f"  Polynomial degree = {deg}")
        print(f"  Tensor rank = {rank}")
        print(f"  Number of samples = {batch_size}")
        print(f"  Simulation time T = {T}, dt = {dt}")
        print(f"  Inverse temperature beta = {beta}")
        print()

    # -------------------------------------------------------------------------
    # Step 1: Generate Dean-Kawasaki samples
    # -------------------------------------------------------------------------
    # The Dean-Kawasaki equation describes the fluctuating density field of
    # interacting Brownian particles. We simulate it on a 1D grid with d cells.
    # Each sample P is a probability distribution (sums to 1, all entries >= 0).

    if verbose:
        print("[Step 1] Generating Dean-Kawasaki samples...")

    P = simulate_dean_kawasaki_1d(
        d=d,
        batch_size=batch_size,
        T=T,
        dt=dt,
        beta=beta,
        seed=seed
    )

    if verbose:
        print(f"  Generated {batch_size} samples of dimension {d}")
        print(f"  Density range: [{P.min():.6f}, {P.max():.6f}]")
        print(f"  Mean density: {P.mean():.6f} (expected: {1/d:.6f})")
        print()

    # -------------------------------------------------------------------------
    # Step 2: Transform to log-coordinates
    # -------------------------------------------------------------------------
    # The density P lives on the probability simplex, which is a constrained
    # space. We map it to unconstrained coordinates using:
    #   s_i = log(P_i) - (1/d) * sum_j log(P_j)
    # This gives s with sum(s) = 0.

    if verbose:
        print("[Step 2] Transforming to log-coordinates...")

    s = samples_to_log_coordinates(P)

    if verbose:
        print(f"  Log-coordinate range: [{s.min():.4f}, {s.max():.4f}]")
        print(f"  Sum constraint check: max|sum(s)| = {np.max(np.abs(np.sum(s, axis=1))):.2e}")
        print()

    # -------------------------------------------------------------------------
    # Step 3: Apply wavelet transform
    # -------------------------------------------------------------------------
    # The Haar wavelet transform decomposes the signal into hierarchical scales.
    # This improves the low-rank structure of the joint density, making it
    # easier to approximate with a tensor network.
    #
    # After DWT, we normalize coefficients to [-1, 1] for better polynomial
    # approximation. The normalization weights are stored for the inverse.

    if verbose:
        print("[Step 3] Applying wavelet transform...")

    y_DWT, weights = normalized_DWT_transform_haar(s, L)

    if verbose:
        print(f"  DWT levels: {list(y_DWT.keys())}")
        for level in [L, 0, -1]:
            if level in y_DWT:
                print(f"  Level {level} shape: {y_DWT[level].shape}, "
                      f"range: [{y_DWT[level].min():.3f}, {y_DWT[level].max():.3f}]")
        print()

    # -------------------------------------------------------------------------
    # Step 4: Build rank dictionary and run FHT-W sketching
    # -------------------------------------------------------------------------
    # The sketching algorithm learns a tensor network representation of the
    # joint density from samples. It works bottom-up on the tree:
    # 1. At leaves: solve for cores using moment matching
    # 2. At internal nodes: combine child information
    # 3. Use randomized SVD for rank truncation

    if verbose:
        print("[Step 4] Running FHT-W density sketching...")
        print(f"  Building rank dictionary...")

    r = build_rank_dictionary(L, deg, rank)

    if verbose:
        print(f"  Number of nodes: {len(r)}")
        print(f"  Starting sketching (this may take a while)...")

    np.random.seed(seed)
    c_density = wavelet_FHT_sketch(
        y_DWT, d, L, deg,
        r=r, s=r,
        debug=False,
        basis_type='Legendre',
        use_extra_function=False
    )

    if verbose:
        print(f"  Sketching complete. Number of cores: {len(c_density)}")
        print()

    # -------------------------------------------------------------------------
    # Step 5: Compute two-point correlations
    # -------------------------------------------------------------------------
    # For each position j, we compute the correlation between position j and
    # a reference position (center of the grid). We compare:
    # - MC: direct sample average
    # - FHT-W: inner product of interpolated observable with density tensor

    if verbose:
        print("[Step 5] Computing two-point correlations...")

    ref_col = d // 2  # Reference column (center)

    true_correlation = np.zeros(d)
    sketch_correlation = np.zeros(d)

    if verbose:
        print(f"  Reference column: {ref_col}")
        print(f"  Computing correlation for {d} columns...")

    for col2 in range(d):
        # Monte Carlo correlation
        true_correlation[col2] = compute_correlation_mc(s, ref_col, col2)

        # FHT-W correlation
        sketch_correlation[col2] = compute_correlation_fht(
            c_density, weights, L, d, deg, r, ref_col, col2, s, seed=seed
        )

        if verbose and (col2 % (d // 4) == 0 or col2 == d - 1):
            print(f"    Column {col2:3d}/{d}: MC={true_correlation[col2]:+.4f}, "
                  f"FHT-W={sketch_correlation[col2]:+.4f}")

    # -------------------------------------------------------------------------
    # Step 6: Compute and report errors
    # -------------------------------------------------------------------------

    error = np.abs(true_correlation - sketch_correlation)
    max_error = np.max(error)
    mean_error = np.mean(error)

    if verbose:
        print()
        print("=" * 70)
        print("Results")
        print("=" * 70)
        print(f"Maximum absolute error: {max_error:.4f}")
        print(f"Mean absolute error:    {mean_error:.4f}")
        print()
        print("Correlation comparison (selected distances from reference):")
        print("-" * 50)
        print(f"{'Distance':>10} | {'MC':>10} | {'FHT-W':>10} | {'Error':>10}")
        print("-" * 50)

        for dist in [0, 1, 2, 4, 8, 16, d//2]:
            if dist < d - ref_col:
                idx = ref_col + dist
                print(f"{dist:>10} | {true_correlation[idx]:>+10.4f} | "
                      f"{sketch_correlation[idx]:>+10.4f} | {error[idx]:>10.4f}")
        print()

    return {
        'true_correlation': true_correlation,
        'sketch_correlation': sketch_correlation,
        'max_error': max_error,
        'mean_error': mean_error,
        'experiment': experiment_name,
        'params': {
            'd': d, 'L': L, 'deg': deg, 'rank': rank,
            'batch_size': batch_size, 'T': T, 'dt': dt, 'beta': beta
        }
    }


def run_2d_experiment(n=8, L=5, deg=15, rank=20, batch_size=12000,
                      T=1.0, dt=0.001, beta=0.05, seed=42,
                      with_potential=False, verbose=True):
    """
    Run 2D Dean-Kawasaki experiment.

    Similar to 1D, but on an n×n grid (d = n²). The 2D grid is flattened
    to 1D for the tensor decomposition.

    Parameters
    ----------
    n : int
        Grid size (n×n grid, so d = n²).
    L : int
        Number of wavelet levels. Must satisfy n² = 2^(L+1).
    deg : int
        Polynomial degree.
    rank : int
        Tensor rank.
    batch_size : int
        Number of samples.
    T : float
        Final time.
    dt : float
        Time step.
    beta : float
        Inverse temperature.
    seed : int
        Random seed.
    with_potential : bool
        Use smaller dt for potential case.
    verbose : bool
        Print progress.

    Returns
    -------
    results : dict
        Same structure as run_1d_experiment.
    """

    d = n * n  # Total dimension

    if with_potential:
        dt = 0.0002

    experiment_name = "2D Dean-Kawasaki " + ("with" if with_potential else "without") + " potential"

    if verbose:
        print("=" * 70)
        print(f"Experiment: {experiment_name}")
        print("=" * 70)
        print(f"Parameters:")
        print(f"  Grid size = {n}×{n} (d = {d})")
        print(f"  Wavelet levels L = {L}")
        print(f"  Polynomial degree = {deg}")
        print(f"  Tensor rank = {rank}")
        print(f"  Number of samples = {batch_size}")
        print(f"  Simulation time T = {T}, dt = {dt}")
        print()

    # Step 1: Generate 2D samples
    if verbose:
        print("[Step 1] Generating 2D Dean-Kawasaki samples...")

    P_2d = simulate_dean_kawasaki_2d(
        n=n, batch_size=batch_size, T=T, dt=dt, beta=beta, seed=seed
    )

    if verbose:
        print(f"  Generated {batch_size} samples of shape {P_2d.shape}")

    # Step 2: Log transform
    if verbose:
        print("[Step 2] Transforming to log-coordinates...")

    s_2d = samples_to_log_coordinates(P_2d)
    s = s_2d.reshape(batch_size, d)  # Flatten 2D to 1D

    # Step 3: Wavelet transform
    if verbose:
        print("[Step 3] Applying wavelet transform...")

    y_DWT, weights = normalized_DWT_transform_haar(s, L)

    # Step 4: Sketching
    if verbose:
        print("[Step 4] Running FHT-W density sketching...")

    r = build_rank_dictionary(L, deg, rank)

    np.random.seed(seed)
    c_density = wavelet_FHT_sketch(
        y_DWT, d, L, deg,
        r=r, s=r,
        debug=False,
        basis_type='Legendre',
        use_extra_function=False
    )

    if verbose:
        print(f"  Sketching complete.")

    # Step 5: Compute 2D correlations
    # Reference point: center of 2D grid
    if verbose:
        print("[Step 5] Computing 2D two-point correlations...")

    ref_i, ref_j = n // 2, n // 2
    ref_col = ref_i * n + ref_j  # Flattened index

    if verbose:
        print(f"  Reference point: ({ref_i}, {ref_j}) = flat index {ref_col}")

    # Store correlations in 2D grid format
    true_correlation_2d = np.zeros((n, n))
    sketch_correlation_2d = np.zeros((n, n))

    for i in range(n):
        for j in range(n):
            col2 = i * n + j

            true_correlation_2d[i, j] = compute_correlation_mc(s, ref_col, col2)
            sketch_correlation_2d[i, j] = compute_correlation_fht(
                c_density, weights, L, d, deg, r, ref_col, col2, s, seed=seed
            )

        if verbose:
            print(f"    Row {i+1}/{n} complete")

    # Compute errors
    error_2d = np.abs(true_correlation_2d - sketch_correlation_2d)
    max_error = np.max(error_2d)
    mean_error = np.mean(error_2d)

    if verbose:
        print()
        print("=" * 70)
        print("Results")
        print("=" * 70)
        print(f"Maximum absolute error: {max_error:.4f}")
        print(f"Mean absolute error:    {mean_error:.4f}")
        print()
        print("Correlation vs Manhattan distance from reference:")
        print("-" * 50)

        # Group by Manhattan distance
        distances = {}
        for i in range(n):
            for j in range(n):
                dist = abs(i - ref_i) + abs(j - ref_j)
                if dist not in distances:
                    distances[dist] = {'mc': [], 'fht': []}
                distances[dist]['mc'].append(true_correlation_2d[i, j])
                distances[dist]['fht'].append(sketch_correlation_2d[i, j])

        print(f"{'Distance':>10} | {'MC Mean':>10} | {'FHT-W Mean':>12} | {'Error':>10}")
        print("-" * 50)
        for dist in sorted(distances.keys()):
            mc_mean = np.mean(distances[dist]['mc'])
            fht_mean = np.mean(distances[dist]['fht'])
            err = abs(mc_mean - fht_mean)
            print(f"{dist:>10} | {mc_mean:>+10.4f} | {fht_mean:>+12.4f} | {err:>10.4f}")
        print()

    return {
        'true_correlation': true_correlation_2d,
        'sketch_correlation': sketch_correlation_2d,
        'max_error': max_error,
        'mean_error': mean_error,
        'experiment': experiment_name,
        'params': {
            'n': n, 'd': d, 'L': L, 'deg': deg, 'rank': rank,
            'batch_size': batch_size, 'T': T, 'dt': dt, 'beta': beta
        }
    }


# =============================================================================
# MAIN FUNCTION
# =============================================================================

def main():
    """
    Main function to run all paper experiments.
    """

    parser = argparse.ArgumentParser(
        description='Run FHT-W paper validation experiments',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument('--quick', action='store_true',
                        help='Run quick test with small parameters')
    parser.add_argument('--1d-only', action='store_true',
                        help='Run only 1D experiments')
    parser.add_argument('--2d-only', action='store_true',
                        help='Run only 2D experiments')
    parser.add_argument('--no-potential', action='store_true',
                        help='Skip experiments with potential')
    parser.add_argument('--output', type=str, default=None,
                        help='Save results to NPZ file')

    args = parser.parse_args()

    print("=" * 70)
    print("FHT-W Paper Validation Experiments")
    print("=" * 70)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    all_results = {}

    # -------------------------------------------------------------------------
    # Define experiment parameters
    # -------------------------------------------------------------------------

    if args.quick:
        # Quick test parameters (for validation)
        params_1d = {'d': 32, 'L': 4, 'deg': 10, 'rank': 8, 'batch_size': 1000, 'T': 0.5}
        params_2d = {'n': 4, 'L': 3, 'deg': 8, 'rank': 6, 'batch_size': 2000, 'T': 0.5}
        print("Running in QUICK mode (reduced parameters for fast testing)")
    else:
        # Paper parameters
        params_1d = {'d': 64, 'L': 5, 'deg': 25, 'rank': 15, 'batch_size': 6000, 'T': 1.0}
        params_2d = {'n': 8, 'L': 5, 'deg': 15, 'rank': 20, 'batch_size': 12000, 'T': 1.0}
        print("Running with PAPER parameters (this will take a while)")

    print()

    # -------------------------------------------------------------------------
    # Run experiments
    # -------------------------------------------------------------------------

    if not args.__dict__.get('2d_only', False):
        # 1D without potential
        print("\n" + "=" * 70)
        print("EXPERIMENT 1: 1D Dean-Kawasaki without potential")
        print("=" * 70 + "\n")

        result_1d_no_pot = run_1d_experiment(
            **params_1d, dt=0.005, with_potential=False
        )
        all_results['1d_no_potential'] = result_1d_no_pot

        # 1D with potential
        if not args.no_potential:
            print("\n" + "=" * 70)
            print("EXPERIMENT 2: 1D Dean-Kawasaki with potential")
            print("=" * 70 + "\n")

            result_1d_pot = run_1d_experiment(
                **params_1d, dt=0.0002, with_potential=True
            )
            all_results['1d_with_potential'] = result_1d_pot

    if not args.__dict__.get('1d_only', False):
        # 2D without potential
        print("\n" + "=" * 70)
        print("EXPERIMENT 3: 2D Dean-Kawasaki without potential")
        print("=" * 70 + "\n")

        result_2d_no_pot = run_2d_experiment(
            **params_2d, dt=0.001, with_potential=False
        )
        all_results['2d_no_potential'] = result_2d_no_pot

        # 2D with potential
        if not args.no_potential:
            print("\n" + "=" * 70)
            print("EXPERIMENT 4: 2D Dean-Kawasaki with potential")
            print("=" * 70 + "\n")

            result_2d_pot = run_2d_experiment(
                **params_2d, dt=0.0002, with_potential=True
            )
            all_results['2d_with_potential'] = result_2d_pot

    # -------------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------------

    print("\n" + "=" * 70)
    print("SUMMARY OF ALL EXPERIMENTS")
    print("=" * 70 + "\n")

    print(f"{'Experiment':<35} | {'Max Error':>10} | {'Mean Error':>10}")
    print("-" * 60)

    for name, result in all_results.items():
        print(f"{result['experiment']:<35} | {result['max_error']:>10.4f} | {result['mean_error']:>10.4f}")

    print()
    print(f"Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Save results if requested
    if args.output:
        np.savez(args.output, **{k: v for k, v in all_results.items()})
        print(f"\nResults saved to: {args.output}")

    return all_results


if __name__ == "__main__":
    main()
