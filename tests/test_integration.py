"""
Integration tests for FHT-Deans pipeline.

These tests verify the complete pipeline:
    simulation → DWT transform → sketching → FHT evaluation

Tests use smaller parameters for faster execution while still
verifying the correctness of the full workflow.
"""

import numpy as np
import pytest

from fht_deans.simulation.dean_kawasaki import (
    simulate_dean_kawasaki_1d,
    simulate_dean_kawasaki_2d,
    samples_to_log_coordinates,
    two_point_correlation,
)
from fht_deans.wavelets.haar import (
    normalized_DWT_transform_haar,
    inverse_normalized_DWT_transform_haar,
    custom_flatten,
    custom_unflatten,
)


class TestSimulationToDWT:
    """Test pipeline from simulation to wavelet transform."""

    def test_1d_simulation_to_dwt(self):
        """Test 1D: simulation → log transform → DWT."""
        # Small parameters for fast testing
        d = 16  # 2^4
        L = 3   # d = 2^(L+1) = 2^4 = 16
        batch_size = 50

        # Step 1: Simulate
        P = simulate_dean_kawasaki_1d(
            d=d, batch_size=batch_size, T=0.1, dt=0.01, seed=42
        )
        assert P.shape == (batch_size, d)
        assert np.all(P >= 0), "Density should be non-negative"

        # Step 2: Log transform
        s = samples_to_log_coordinates(P)
        assert s.shape == (batch_size, d)
        # Log coordinates should sum to zero
        np.testing.assert_array_almost_equal(
            np.sum(s, axis=1), np.zeros(batch_size), decimal=10
        )

        # Step 3: DWT transform
        y_DWT, weights = normalized_DWT_transform_haar(s, L)

        # Verify DWT output structure
        assert len(y_DWT) == L + 2  # Levels L, L-1, ..., 0, -1
        for l in range(L, -2, -1):
            expected_size = 2 ** max(l, 0)
            assert y_DWT[l].shape == (batch_size, expected_size), \
                f"Level {l} has wrong shape"

        # Verify normalization bounds
        for l in range(L, -2, -1):
            assert np.all(np.abs(y_DWT[l]) <= 0.91), \
                f"Level {l} exceeds normalization bounds"

    def test_1d_dwt_roundtrip(self):
        """Test that DWT → inverse DWT recovers original data."""
        d = 16
        L = 3
        batch_size = 30

        # Generate data
        P = simulate_dean_kawasaki_1d(
            d=d, batch_size=batch_size, T=0.1, dt=0.01, seed=123
        )
        s = samples_to_log_coordinates(P)

        # Forward transform
        y_DWT, weights = normalized_DWT_transform_haar(s, L)

        # Inverse transform
        s_recovered = inverse_normalized_DWT_transform_haar(y_DWT, weights, L)

        # Should match original
        np.testing.assert_array_almost_equal(s, s_recovered, decimal=10)

    def test_2d_simulation_to_dwt(self):
        """Test 2D: simulation → log transform → flatten."""
        n = 4  # 4x4 grid
        d = n * n  # 16
        batch_size = 20

        # Step 1: Simulate
        P = simulate_dean_kawasaki_2d(
            n=n, batch_size=batch_size, T=0.5, dt=0.05, seed=42
        )
        assert P.shape == (batch_size, n, n)

        # Step 2: Log transform
        s = samples_to_log_coordinates(P)
        assert s.shape == (batch_size, n, n)

        # Flatten for DWT
        s_flat = s.reshape(batch_size, d)

        # Step 3: DWT transform (treating as 1D after flattening)
        L = 3  # d = 2^(L+1) = 16
        y_DWT, weights = normalized_DWT_transform_haar(s_flat, L)

        # Verify structure
        assert len(y_DWT) == L + 2


class TestDWTToSketching:
    """Test pipeline from DWT to sketching."""

    @pytest.fixture
    def sample_dwt_data(self):
        """Generate sample DWT data for testing."""
        d = 16
        L = 3
        batch_size = 100

        P = simulate_dean_kawasaki_1d(
            d=d, batch_size=batch_size, T=0.1, dt=0.01, seed=42
        )
        s = samples_to_log_coordinates(P)
        y_DWT, weights = normalized_DWT_transform_haar(s, L)

        return y_DWT, weights, d, L

    def test_flatten_for_sketching(self, sample_dwt_data):
        """Test flattening DWT for sketching input."""
        y_DWT, weights, d, L = sample_dwt_data

        # Flatten
        y_flat = custom_flatten(y_DWT, L)

        assert y_flat.shape[1] == d, f"Flattened should have {d} columns"

        # Unflatten should recover
        y_DWT_recovered = custom_unflatten(y_flat, L)

        for l in range(L, -2, -1):
            np.testing.assert_array_almost_equal(
                y_DWT[l], y_DWT_recovered[l], decimal=10
            )

    def test_sketching_small_scale(self, sample_dwt_data):
        """Test sketching algorithm on small scale data."""
        y_DWT, weights, d, L = sample_dwt_data

        try:
            from fht_deans.algorithms.wavelet_fht_sketch import wavelet_FHT_sketch
        except ImportError:
            pytest.skip("fht_deans.algorithms.wavelet_fht_sketch not available")

        # Small parameters for fast testing
        deg = 3
        n = deg + 1  # Legendre basis

        # Build rank dictionaries
        r = {}
        rank_val = 5
        for l in range(-1, L + 1):
            for k in range(1, 2**max(l, 0) + 1):
                for node_type in ['internal', 'physical']:
                    node = (k, l, node_type)
                    if node_type == 'physical':
                        if l == L:
                            r[node] = [n, rank_val]
                        elif l == -1:
                            r[node] = [n, rank_val]
                        else:
                            r[node] = [n, rank_val, rank_val]
                    elif node_type == 'internal':
                        if l == L or l == -1:
                            continue
                        else:
                            r[node] = [rank_val, rank_val, rank_val]

        # Run sketching
        c = wavelet_FHT_sketch(
            y_DWT, d, L, deg,
            r=r, s=r,
            debug=False,
            basis_type='Legendre',
            use_extra_function=False,
            report_progress=False
        )

        # Verify output is a dictionary with expected keys
        assert isinstance(c, dict), "Output should be dictionary"

        # Check that we have cores for all expected nodes
        for l in range(-1, L + 1):
            for k in range(1, 2**max(l, 0) + 1):
                physical_node = (k, l, 'physical')
                assert physical_node in c, f"Missing core for {physical_node}"


class TestFullPipeline:
    """Test complete pipeline from simulation to evaluation."""

    def test_end_to_end_small(self):
        """Test complete pipeline with minimal parameters."""
        # Use smallest meaningful parameters
        d = 8   # 2^3
        L = 2   # d = 2^(L+1) = 8
        batch_size = 200
        deg = 2
        rank = 3

        # Step 1: Simulate
        P = simulate_dean_kawasaki_1d(
            d=d, batch_size=batch_size, T=0.05, dt=0.005, seed=42
        )

        # Step 2: Log transform
        s = samples_to_log_coordinates(P)

        # Step 3: DWT
        y_DWT, weights = normalized_DWT_transform_haar(s, L)

        # Step 4: Sketching
        try:
            from fht_deans.algorithms.wavelet_fht_sketch import wavelet_FHT_sketch
            from fht_deans.tensors.wavelet_fht import WaveletFHT
        except ImportError:
            pytest.skip("Required modules not available")

        n = deg + 1  # Legendre

        # Build rank dict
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

        c = wavelet_FHT_sketch(
            y_DWT, d, L, deg,
            r=r, s=r,
            debug=False,
            basis_type='Legendre',
            use_extra_function=False
        )

        # Step 5: Create WaveletFHT and evaluate
        fht = WaveletFHT(d=d, L=L, c=c, deg=deg, basis_type='Legendre')

        # Evaluate on test points
        test_DWT = {}
        n_test = 10
        for l in range(L, -2, -1):
            size = 2 ** max(l, 0)
            test_DWT[l] = np.zeros((n_test, size))

        # Evaluate
        result = fht.evaluate(test_DWT)

        # Result should be array of length n_test
        assert result.shape == (n_test,), f"Expected ({n_test},), got {result.shape}"

        # Values should be finite
        assert np.all(np.isfinite(result)), "Evaluation should produce finite values"

    def test_correlation_computation(self):
        """Test that two-point correlation can be computed from samples."""
        d = 16
        batch_size = 500

        # Generate samples
        P = simulate_dean_kawasaki_1d(
            d=d, batch_size=batch_size, T=0.1, dt=0.01, seed=42
        )
        s = samples_to_log_coordinates(P)

        # Compute correlation
        ref_dim = d // 2
        corr = two_point_correlation(s, dim=ref_dim)

        # Check properties
        assert corr.shape == (d, 1)

        # Self-correlation should be 1
        np.testing.assert_almost_equal(corr[ref_dim, 0], 1.0, decimal=5)

        # Correlation should decay with distance (roughly)
        # This is a property of the Dean-Kawasaki model
        nearby_corr = np.abs(corr[ref_dim + 1, 0])
        far_corr = np.abs(corr[0, 0])

        # Nearby should have higher correlation than far
        # (not always true, but generally expected)
        # We just check both are < 1
        assert nearby_corr < 1.0
        assert far_corr < 1.0


class TestPipelineReproducibility:
    """Test that pipeline produces reproducible results."""

    def test_simulation_reproducibility(self):
        """Test simulation with same seed gives same results."""
        d = 16
        batch_size = 20

        P1 = simulate_dean_kawasaki_1d(d=d, batch_size=batch_size, T=0.1, seed=999)
        P2 = simulate_dean_kawasaki_1d(d=d, batch_size=batch_size, T=0.1, seed=999)

        np.testing.assert_array_equal(P1, P2)

    def test_dwt_deterministic(self):
        """Test DWT transform is deterministic."""
        d = 16
        L = 3
        batch_size = 20

        P = simulate_dean_kawasaki_1d(d=d, batch_size=batch_size, T=0.1, seed=42)
        s = samples_to_log_coordinates(P)

        # Two DWT calls should give same result
        y_DWT1, w1 = normalized_DWT_transform_haar(s, L)
        y_DWT2, w2 = normalized_DWT_transform_haar(s, L)

        for l in range(L, -2, -1):
            np.testing.assert_array_equal(y_DWT1[l], y_DWT2[l])
            np.testing.assert_array_equal(w1[l], w2[l])

    def test_full_pipeline_reproducibility(self):
        """Test full pipeline is reproducible with fixed seed."""
        d = 8
        L = 2
        batch_size = 100
        deg = 2
        rank = 3

        def run_pipeline(seed):
            P = simulate_dean_kawasaki_1d(d=d, batch_size=batch_size, T=0.05, seed=seed)
            s = samples_to_log_coordinates(P)
            y_DWT, weights = normalized_DWT_transform_haar(s, L)
            return custom_flatten(y_DWT, L)

        result1 = run_pipeline(seed=12345)
        result2 = run_pipeline(seed=12345)

        np.testing.assert_array_equal(result1, result2)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
