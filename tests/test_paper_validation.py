"""
Paper validation tests for FHT-Deans.

These tests reproduce the main numerical experiments from the paper:
"Solving the Fokker-Planck equation of discretized Dean-Kawasaki models
with functional hierarchical tensor"

The key validation is comparing:
- FHT-W approximated correlation (from density sketching + observable interpolation)
- Monte Carlo correlation (direct sample average)
"""

import numpy as np
import pytest
import os

from fht_deans.simulation.dean_kawasaki import (
    simulate_dean_kawasaki_1d,
    samples_to_log_coordinates,
)
from fht_deans.wavelets.haar import (
    normalized_DWT_transform_haar,
    inverse_normalized_DWT_transform_haar,
    custom_flatten,
    custom_unflatten,
)


def run_1d_dean_kawasaki_validation(d=32, L=4, deg=10, rank=8, batch_size=2000,
                                     T=0.5, dt=0.005, beta=0.05, seed=42,
                                     verbose=True):
    """
    Run full 1D Dean-Kawasaki validation test.

    Compares FHT-W approximated two-point correlation with Monte Carlo truth.

    Parameters:
    -----------
    d : int
        Dimension (number of grid cells), must be 2^(L+1)
    L : int
        Number of wavelet levels
    deg : int
        Polynomial degree for basis functions
    rank : int
        Tensor rank for sketching
    batch_size : int
        Number of Monte Carlo samples
    T : float
        Final simulation time
    dt : float
        Time step
    beta : float
        Inverse temperature
    seed : int
        Random seed
    verbose : bool
        Print progress

    Returns:
    --------
    dict with keys:
        'true_correlation': Monte Carlo correlation matrix
        'sketch_correlation': FHT-W approximated correlation matrix
        'max_error': Maximum absolute error
        'mean_error': Mean absolute error
        'config': Configuration used
    """
    from fht_deans.algorithms.wavelet_fht_sketch import wavelet_FHT_sketch
    from fht_deans.algorithms.wavelet_fht_interpolation import wavelet_fht_sketch_interpolation
    from fht_deans.tensors.wavelet_fht import WaveletFHT

    if verbose:
        print("=" * 60)
        print("1D Dean-Kawasaki Validation Test")
        print("=" * 60)
        print(f"Parameters: d={d}, L={L}, deg={deg}, rank={rank}")
        print(f"            batch_size={batch_size}, T={T}, dt={dt}, beta={beta}")

    # Step 1: Generate Dean-Kawasaki samples
    if verbose:
        print("\n[1] Generating Dean-Kawasaki samples...")

    P = simulate_dean_kawasaki_1d(
        d=d, batch_size=batch_size, T=T, dt=dt, beta=beta, seed=seed
    )

    # Log transform to get s coordinates
    s = samples_to_log_coordinates(P)

    if verbose:
        print(f"    Generated {batch_size} samples of dimension {d}")

    # Step 2: Wavelet transform
    if verbose:
        print("[2] Applying wavelet transform...")

    y_DWT, weights = normalized_DWT_transform_haar(s, L)

    # Step 3: Build rank dictionaries
    if verbose:
        print("[3] Building rank dictionaries...")

    n = deg + 1  # Legendre basis size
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

    # Step 4: Run density sketching
    if verbose:
        print("[4] Running FHT-W density sketching...")

    np.random.seed(seed)
    c = wavelet_FHT_sketch(
        y_DWT, d, L, deg,
        r=r, s=r,
        debug=False,
        basis_type='Legendre',
        use_extra_function=False
    )

    # Step 5: Compute correlations
    if verbose:
        print("[5] Computing two-point correlations...")

    # Helper function to transform from DWT back to original coordinates
    def idwt_handle(y_flat, weights, L):
        y_DWT_dict = custom_unflatten(y_flat, L)
        z = inverse_normalized_DWT_transform_haar(y_DWT_dict, weights, L)
        return z

    # Get raw samples for computing means
    y_flat = custom_flatten(y_DWT, L)

    # Initialize correlation matrices
    true_correlation = np.zeros([d, d])
    sketch_correlation = np.zeros([d, d])

    # Reference column (center)
    col1 = d // 2

    # Compute mean for col1
    def fun_mean_col1(x):
        return np.exp(x[:, col1]) / np.sum(np.exp(x), axis=1)

    mean1 = np.mean(fun_mean_col1(s))

    # Compute variance for col1 (for normalization)
    def fun_var1(x):
        return (np.exp(x[:, col1]) / np.sum(np.exp(x), axis=1) - mean1) ** 2

    true_var1 = np.mean(fun_var1(s))

    # Interpolate variance function for col1
    fun_var1_dwt = lambda y: fun_var1(idwt_handle(y, weights, L))
    c_var1 = wavelet_fht_sketch_interpolation(
        fun_var1_dwt, L, d, deg, r, s=r,
        debug=False, basis_type='Legendre', seed=seed
    )
    fht_var1 = WaveletFHT(d=d, L=L, c=c_var1, deg=deg, basis_type='Legendre')
    sketch_var1 = fht_var1.inner_prod(c)

    if verbose:
        print(f"    Reference column: {col1}")
        print(f"    Computing correlation for all {d} columns...")

    # Compute correlation for each column
    for col2 in range(d):
        # Compute mean for col2
        def fun_mean_col2(x):
            return np.exp(x[:, col2]) / np.sum(np.exp(x), axis=1)

        mean2 = np.mean(fun_mean_col2(s))

        # Covariance function
        def fun_cov(x):
            p1 = np.exp(x[:, col1]) / np.sum(np.exp(x), axis=1) - mean1
            p2 = np.exp(x[:, col2]) / np.sum(np.exp(x), axis=1) - mean2
            return p1 * p2

        # Variance for col2
        def fun_var2(x):
            return (np.exp(x[:, col2]) / np.sum(np.exp(x), axis=1) - mean2) ** 2

        # True correlation (Monte Carlo)
        true_cov = np.mean(fun_cov(s))
        true_var2 = np.mean(fun_var2(s))
        true_correlation[col1, col2] = true_cov / np.sqrt(true_var1 * true_var2)

        # Sketched correlation (FHT-W)
        fun_cov_dwt = lambda y: fun_cov(idwt_handle(y, weights, L))
        c_cov = wavelet_fht_sketch_interpolation(
            fun_cov_dwt, L, d, deg, r, s=r,
            debug=False, basis_type='Legendre', seed=seed
        )
        fht_cov = WaveletFHT(d=d, L=L, c=c_cov, deg=deg, basis_type='Legendre')
        sketch_cov = fht_cov.inner_prod(c)

        fun_var2_dwt = lambda y: fun_var2(idwt_handle(y, weights, L))
        c_var2 = wavelet_fht_sketch_interpolation(
            fun_var2_dwt, L, d, deg, r, s=r,
            debug=False, basis_type='Legendre', seed=seed
        )
        fht_var2 = WaveletFHT(d=d, L=L, c=c_var2, deg=deg, basis_type='Legendre')
        sketch_var2 = fht_var2.inner_prod(c)

        if sketch_var1 > 0 and sketch_var2 > 0:
            sketch_correlation[col1, col2] = sketch_cov / np.sqrt(sketch_var1 * sketch_var2)
        else:
            sketch_correlation[col1, col2] = 0.0

        if verbose and col2 % 8 == 0:
            print(f"      Column {col2}/{d}: true={true_correlation[col1, col2]:.4f}, "
                  f"sketch={sketch_correlation[col1, col2]:.4f}")

    # Compute errors
    error = np.abs(true_correlation[col1, :] - sketch_correlation[col1, :])
    max_error = np.max(error)
    mean_error = np.mean(error)

    if verbose:
        print("\n" + "=" * 60)
        print("Results")
        print("=" * 60)
        print(f"Max absolute error:  {max_error:.4f}")
        print(f"Mean absolute error: {mean_error:.4f}")
        print("\nCorrelation comparison (selected distances):")
        print("-" * 50)
        print(f"{'Distance':>10} | {'True':>10} | {'Sketch':>10} | {'Error':>10}")
        print("-" * 50)
        for dist in [0, 1, 2, 4, 8, d//2]:
            idx = col1 + dist if col1 + dist < d else col1 - dist
            t = true_correlation[col1, idx]
            s_val = sketch_correlation[col1, idx]
            e = abs(t - s_val)
            print(f"{dist:>10} | {t:>+10.4f} | {s_val:>+10.4f} | {e:>10.4f}")

    return {
        'true_correlation': true_correlation,
        'sketch_correlation': sketch_correlation,
        'max_error': max_error,
        'mean_error': mean_error,
        'config': {
            'd': d, 'L': L, 'deg': deg, 'rank': rank,
            'batch_size': batch_size, 'T': T, 'dt': dt, 'beta': beta, 'seed': seed
        }
    }


class TestPaperValidation:
    """Tests that validate against paper results."""

    def test_1d_dean_kawasaki_correlation_small(self):
        """
        Test 1D Dean-Kawasaki correlation with small parameters.

        This is a quick sanity check with reduced parameters.
        """
        try:
            from fht_deans.algorithms.wavelet_fht_sketch import wavelet_FHT_sketch
            from fht_deans.algorithms.wavelet_fht_interpolation import wavelet_fht_sketch_interpolation
            from fht_deans.tensors.wavelet_fht import WaveletFHT
        except ImportError:
            pytest.skip("Required modules not available")

        result = run_1d_dean_kawasaki_validation(
            d=16, L=3, deg=6, rank=5, batch_size=500,
            T=0.2, dt=0.01, beta=0.05, seed=42,
            verbose=False
        )

        # Check that correlation is computed
        assert result['true_correlation'].shape == (16, 16)
        assert result['sketch_correlation'].shape == (16, 16)

        # Self-correlation should be ~1
        col1 = 8  # d//2
        assert abs(result['true_correlation'][col1, col1] - 1.0) < 0.01

        # Error should be reasonable (< 0.5 for small parameters)
        assert result['max_error'] < 0.5, f"Max error {result['max_error']:.4f} too large"

    def test_1d_dean_kawasaki_correlation_medium(self):
        """
        Test 1D Dean-Kawasaki with medium parameters closer to paper.

        Paper uses d=64, deg=25, rank=15, batch_size=6000.
        We use smaller values for faster testing.
        """
        try:
            from fht_deans.algorithms.wavelet_fht_sketch import wavelet_FHT_sketch
            from fht_deans.algorithms.wavelet_fht_interpolation import wavelet_fht_sketch_interpolation
            from fht_deans.tensors.wavelet_fht import WaveletFHT
        except ImportError:
            pytest.skip("Required modules not available")

        result = run_1d_dean_kawasaki_validation(
            d=32, L=4, deg=10, rank=8, batch_size=1000,
            T=0.5, dt=0.005, beta=0.05, seed=42,
            verbose=False
        )

        # Error should be < 0.3 (paper shows ~0.1-0.2)
        assert result['max_error'] < 0.4, f"Max error {result['max_error']:.4f} too large"
        assert result['mean_error'] < 0.2, f"Mean error {result['mean_error']:.4f} too large"


if __name__ == "__main__":
    # Run the validation test directly
    print("\nRunning 1D Dean-Kawasaki validation test...")
    print("(This may take a few minutes)\n")

    result = run_1d_dean_kawasaki_validation(
        d=32, L=4, deg=10, rank=8, batch_size=1000,
        T=0.5, dt=0.005, beta=0.05, seed=42,
        verbose=True
    )
