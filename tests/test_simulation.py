"""
Tests for Dean-Kawasaki simulation module.

Tests the numerical simulation of the Dean-Kawasaki SDE.
"""

import numpy as np
import pytest

from fht_deans.simulation.dean_kawasaki import (
    simulate_dean_kawasaki_1d,
    simulate_dean_kawasaki_2d,
    samples_to_log_coordinates,
    two_point_correlation,
)


class TestSimulation1D:
    """Tests for 1D Dean-Kawasaki simulation."""

    def test_output_shape(self):
        """Test output shape is correct."""
        d = 16
        batch_size = 10

        P = simulate_dean_kawasaki_1d(
            d=d, batch_size=batch_size, T=0.01, dt=0.001, seed=42
        )

        assert P.shape == (batch_size, d)

    def test_output_positive(self):
        """Test output is non-negative."""
        P = simulate_dean_kawasaki_1d(
            d=16, batch_size=10, T=0.01, dt=0.001, seed=42
        )

        assert np.all(P >= 0), "Density should be non-negative"

    def test_mass_conservation(self):
        """Test that total mass is approximately conserved."""
        d = 16
        P = simulate_dean_kawasaki_1d(
            d=d, batch_size=10, T=0.1, dt=0.001, seed=42
        )

        # FVM initialization uses np.ones(d), so total mass = d
        # Mass should be approximately conserved throughout simulation
        row_sums = np.sum(P, axis=1)
        np.testing.assert_array_almost_equal(
            row_sums, np.ones(10) * d, decimal=1,
            err_msg="Mass should be approximately conserved"
        )

    def test_reproducibility(self):
        """Test that seed gives reproducible results."""
        P1 = simulate_dean_kawasaki_1d(
            d=16, batch_size=5, T=0.01, dt=0.001, seed=123
        )
        P2 = simulate_dean_kawasaki_1d(
            d=16, batch_size=5, T=0.01, dt=0.001, seed=123
        )

        np.testing.assert_array_equal(P1, P2)


class TestSimulation2D:
    """Tests for 2D Dean-Kawasaki simulation."""

    def test_output_shape(self):
        """Test output shape is correct."""
        n = 4
        batch_size = 5

        P = simulate_dean_kawasaki_2d(
            n=n, batch_size=batch_size, T=0.1, dt=0.01, seed=42
        )

        assert P.shape == (batch_size, n, n)

    def test_output_positive(self):
        """Test output is non-negative."""
        P = simulate_dean_kawasaki_2d(
            n=4, batch_size=5, T=0.1, dt=0.01, seed=42
        )

        assert np.all(P >= 0), "Density should be non-negative"


class TestLogCoordinates:
    """Tests for log coordinate transformation."""

    def test_log_transform_2d(self):
        """Test 2D log transformation."""
        d = 10
        n_samples = 20

        # Create valid probability distributions
        P = np.random.dirichlet(np.ones(d), size=n_samples)

        s = samples_to_log_coordinates(P)

        # Each row should sum to zero
        row_sums = np.sum(s, axis=1)
        np.testing.assert_array_almost_equal(
            row_sums, np.zeros(n_samples), decimal=10,
            err_msg="Log coordinates should sum to zero"
        )

    def test_log_transform_3d(self):
        """Test 3D log transformation."""
        n = 4
        n_samples = 10

        # Create valid probability distributions
        P = np.random.rand(n_samples, n, n)
        P = P / np.sum(P, axis=(1, 2), keepdims=True)

        s = samples_to_log_coordinates(P)

        # Each sample should sum to zero
        sums = np.sum(s, axis=(1, 2))
        np.testing.assert_array_almost_equal(
            sums, np.zeros(n_samples), decimal=10
        )


class TestTwoPointCorrelation:
    """Tests for two-point correlation computation."""

    def test_correlation_shape(self):
        """Test output shape."""
        d = 10
        n_samples = 100
        samples = np.random.randn(n_samples, d)

        corr = two_point_correlation(samples, dim=5)

        assert corr.shape == (d, 1)

    def test_self_correlation(self):
        """Test that self-correlation is 1."""
        d = 10
        n_samples = 100
        samples = np.random.randn(n_samples, d)

        corr = two_point_correlation(samples, dim=5)

        # Self-correlation should be 1
        np.testing.assert_almost_equal(corr[5, 0], 1.0, decimal=5)

    def test_uncorrelated_dimensions(self):
        """Test that independent dimensions have low correlation."""
        d = 10
        n_samples = 1000
        samples = np.random.randn(n_samples, d)  # Independent

        corr = two_point_correlation(samples, dim=0)

        # Off-diagonal correlations should be small for independent data
        off_diag = np.abs(corr[1:, 0])
        assert np.all(off_diag < 0.2), "Independent dims should have low correlation"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
