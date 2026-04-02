#!/usr/bin/env python3
"""
Generate reference data for regression tests.

This script generates deterministic reference outputs that can be used
to verify the numerical reproducibility of the FHT-Deans pipeline.

Usage:
    python tests/generate_reference_data.py

The reference data is stored in tests/reference_data/ and should be
committed to the repository.
"""

import numpy as np
import os

from fht_deans.simulation.dean_kawasaki import (
    simulate_dean_kawasaki_1d,
    simulate_dean_kawasaki_2d,
    samples_to_log_coordinates,
    two_point_correlation,
)
from fht_deans.wavelets.haar import (
    normalized_DWT_transform_haar,
    custom_flatten,
)

REFERENCE_DIR = os.path.join(os.path.dirname(__file__), 'reference_data')


def generate_simulation_reference():
    """Generate reference simulation outputs."""
    print("Generating simulation reference data...")

    # 1D simulation reference - small scale for testing
    d = 16
    batch_size = 100
    seed = 42

    P_1d = simulate_dean_kawasaki_1d(
        d=d, batch_size=batch_size, T=0.1, dt=0.01, seed=seed
    )
    s_1d = samples_to_log_coordinates(P_1d)

    np.savez(
        os.path.join(REFERENCE_DIR, 'simulation_1d_reference.npz'),
        P=P_1d,
        s=s_1d,
        d=d,
        batch_size=batch_size,
        seed=seed,
        T=0.1,
        dt=0.01,
    )
    print(f"  Saved 1D simulation reference: shape={P_1d.shape}")

    # 2D simulation reference
    n = 4
    d_2d = n * n
    batch_size_2d = 50

    P_2d = simulate_dean_kawasaki_2d(
        n=n, batch_size=batch_size_2d, T=0.5, dt=0.05, seed=seed
    )
    s_2d = samples_to_log_coordinates(P_2d)

    np.savez(
        os.path.join(REFERENCE_DIR, 'simulation_2d_reference.npz'),
        P=P_2d,
        s=s_2d,
        n=n,
        batch_size=batch_size_2d,
        seed=seed,
        T=0.5,
        dt=0.05,
    )
    print(f"  Saved 2D simulation reference: shape={P_2d.shape}")


def generate_dwt_reference():
    """Generate reference DWT outputs."""
    print("Generating DWT reference data...")

    # Use deterministic input
    np.random.seed(123)
    d = 16
    L = 3
    n_samples = 50

    # Generate random input (simulating log-transformed density)
    s = np.random.randn(n_samples, d)
    s = s - np.mean(s, axis=1, keepdims=True)  # Center

    y_DWT, weights = normalized_DWT_transform_haar(s, L)
    y_flat = custom_flatten(y_DWT, L)

    # Save reference
    ref_data = {
        's_input': s,
        'y_flat': y_flat,
        'd': d,
        'L': L,
        'n_samples': n_samples,
    }
    # Add DWT levels
    for l in range(L, -2, -1):
        ref_data[f'y_DWT_level_{l}'] = y_DWT[l]
        ref_data[f'weights_level_{l}'] = weights[l]

    np.savez(os.path.join(REFERENCE_DIR, 'dwt_reference.npz'), **ref_data)
    print(f"  Saved DWT reference: L={L}, d={d}")


def generate_correlation_reference():
    """Generate reference correlation outputs."""
    print("Generating correlation reference data...")

    # Use simulation data for correlation reference
    d = 32
    batch_size = 500
    seed = 42

    P = simulate_dean_kawasaki_1d(
        d=d, batch_size=batch_size, T=0.2, dt=0.01, seed=seed
    )
    s = samples_to_log_coordinates(P)

    # Compute correlations from multiple reference points
    ref_dims = [0, d//4, d//2, 3*d//4]
    correlations = {}

    for ref_dim in ref_dims:
        corr = two_point_correlation(s, dim=ref_dim)
        correlations[f'corr_dim_{ref_dim}'] = corr

    np.savez(
        os.path.join(REFERENCE_DIR, 'correlation_reference.npz'),
        s=s,
        d=d,
        batch_size=batch_size,
        seed=seed,
        ref_dims=ref_dims,
        **correlations,
    )
    print(f"  Saved correlation reference: d={d}, ref_dims={ref_dims}")


def generate_sketching_reference():
    """Generate reference sketching outputs (small scale)."""
    print("Generating sketching reference data...")

    try:
        from fht_deans.algorithms.wavelet_fht_sketch import wavelet_FHT_sketch
    except ImportError:
        print("  Skipping: fht_deans.algorithms.wavelet_fht_sketch not available")
        return

    # Very small scale for fast testing
    d = 8
    L = 2
    batch_size = 200
    deg = 2
    rank = 3
    seed = 42

    # Generate data
    P = simulate_dean_kawasaki_1d(d=d, batch_size=batch_size, T=0.05, dt=0.005, seed=seed)
    s = samples_to_log_coordinates(P)
    y_DWT, weights = normalized_DWT_transform_haar(s, L)

    # Build rank dict
    n = deg + 1  # Legendre
    r = {}
    for l in range(-1, L + 1):
        for k in range(1, 2**max(l, 0) + 1):
            for node_type in ['internal', 'physical']:
                node = (k, l, node_type)
                if node_type == 'physical':
                    if l == L or l == -1:
                        r[node] = [n, rank]
                    else:
                        r[node] = [n, rank, rank]
                elif node_type == 'internal':
                    if l not in [L, -1]:
                        r[node] = [rank, rank, rank]

    # Run sketching
    np.random.seed(seed)  # For reproducibility of any random operations in sketching
    c = wavelet_FHT_sketch(
        y_DWT, d, L, deg,
        r=r, s=r,
        debug=False,
        basis_type='Legendre',
        use_extra_function=False
    )

    # Save reference (convert dict keys to strings for npz)
    ref_data = {
        'd': d,
        'L': L,
        'deg': deg,
        'rank': rank,
        'seed': seed,
        'batch_size': batch_size,
    }

    # Save tensor cores
    for key, value in c.items():
        # Convert tuple key to string
        key_str = f"c_{key[0]}_{key[1]}_{key[2]}"
        ref_data[key_str] = value

    np.savez(os.path.join(REFERENCE_DIR, 'sketching_reference.npz'), **ref_data)
    print(f"  Saved sketching reference: d={d}, L={L}, deg={deg}")


def generate_paper_parameters_reference():
    """Generate reference data matching paper Table 1 parameters (scaled down)."""
    print("Generating paper parameters reference data...")

    # Scaled down version of paper parameters for testing
    # Paper uses d=64, we use d=16 for faster testing

    # 1D DK without potential (scaled)
    config_1d_no_potential = {
        'd': 16,
        'L': 3,
        'beta': 0.05,
        'batch_size': 200,
        'T': 0.5,
        'dt': 0.005,
        'seed': 42,
    }

    P = simulate_dean_kawasaki_1d(
        d=config_1d_no_potential['d'],
        beta=config_1d_no_potential['beta'],
        batch_size=config_1d_no_potential['batch_size'],
        T=config_1d_no_potential['T'],
        dt=config_1d_no_potential['dt'],
        seed=config_1d_no_potential['seed'],
    )
    s = samples_to_log_coordinates(P)
    y_DWT, weights = normalized_DWT_transform_haar(s, config_1d_no_potential['L'])

    # Compute statistics for reference
    mean_s = np.mean(s, axis=0)
    std_s = np.std(s, axis=0)
    corr_center = two_point_correlation(s, dim=config_1d_no_potential['d']//2)

    np.savez(
        os.path.join(REFERENCE_DIR, 'paper_1d_no_potential_reference.npz'),
        config=config_1d_no_potential,
        mean_s=mean_s,
        std_s=std_s,
        corr_center=corr_center,
        # Store some DWT statistics
        dwt_L_mean=np.mean(y_DWT[config_1d_no_potential['L']], axis=0),
        dwt_L_std=np.std(y_DWT[config_1d_no_potential['L']], axis=0),
    )
    print(f"  Saved paper 1D reference")


def main():
    """Generate all reference data."""
    os.makedirs(REFERENCE_DIR, exist_ok=True)

    print("=" * 50)
    print("Generating Reference Data for Regression Tests")
    print("=" * 50)
    print()

    generate_simulation_reference()
    generate_dwt_reference()
    generate_correlation_reference()
    generate_sketching_reference()
    generate_paper_parameters_reference()

    print()
    print("=" * 50)
    print("Reference data generation complete!")
    print(f"Files saved to: {REFERENCE_DIR}")
    print("=" * 50)


if __name__ == "__main__":
    main()
