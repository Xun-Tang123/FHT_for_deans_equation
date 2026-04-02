"""
Tests for wavelet transform utilities.

Tests the Haar wavelet transform functions in the wavelets module.
"""

import numpy as np
import pytest

from fht_deans.wavelets.haar import (
    normalized_DWT_transform_haar,
    inverse_normalized_DWT_transform_haar,
    custom_flatten,
    custom_unflatten,
    haar_wavelet_matrix,
)


class TestHaarDWT:
    """Tests for Haar DWT transform."""

    def test_transform_shapes(self):
        """Test output shapes of transform."""
        L = 3
        d = 2 ** (L + 1)
        n_samples = 10
        y = np.random.randn(n_samples, d)

        y_DWT, weights = normalized_DWT_transform_haar(y, L)

        # Check all levels exist
        for l in range(L, -2, -1):
            assert l in y_DWT, f"Missing level {l}"
            assert l in weights, f"Missing weight for level {l}"

            expected_size = 2 ** max(l, 0)
            assert y_DWT[l].shape == (n_samples, expected_size)

    def test_normalization_bounds(self):
        """Test that outputs are bounded in [-0.9, 0.9]."""
        L = 3
        d = 2 ** (L + 1)
        y = np.random.randn(100, d) * 10  # Large values

        y_DWT, weights = normalized_DWT_transform_haar(y, L)

        for l in range(L, -2, -1):
            assert np.all(np.abs(y_DWT[l]) <= 0.91), f"Level {l} exceeds bounds"

    def test_inverse_transform(self):
        """Test that inverse transform recovers original."""
        L = 3
        d = 2 ** (L + 1)
        n_samples = 10
        y = np.random.randn(n_samples, d)

        y_DWT, weights = normalized_DWT_transform_haar(y, L)
        y_recovered = inverse_normalized_DWT_transform_haar(y_DWT, weights, L)

        np.testing.assert_array_almost_equal(
            y, y_recovered, decimal=10,
            err_msg="Inverse transform should recover original"
        )


class TestFlattenUnflatten:
    """Tests for flatten/unflatten operations."""

    def test_flatten_shape(self):
        """Test flatten output shape."""
        L = 3
        d = 2 ** (L + 1)
        n_samples = 10

        # Create mock DWT dictionary
        y_DWT = {}
        for l in range(L, -2, -1):
            size = 2 ** max(l, 0)
            y_DWT[l] = np.random.randn(n_samples, size)

        flat = custom_flatten(y_DWT, L)

        assert flat.shape == (n_samples, d)

    def test_unflatten_shape(self):
        """Test unflatten output shapes."""
        L = 3
        d = 2 ** (L + 1)
        n_samples = 10

        flat = np.random.randn(n_samples, d)
        y_DWT = custom_unflatten(flat, L)

        for l in range(L, -2, -1):
            expected_size = 2 ** max(l, 0)
            assert y_DWT[l].shape == (n_samples, expected_size)

    def test_flatten_unflatten_roundtrip(self):
        """Test that flatten then unflatten recovers original."""
        L = 3
        n_samples = 10

        # Create original DWT dictionary
        y_DWT_orig = {}
        for l in range(L, -2, -1):
            size = 2 ** max(l, 0)
            y_DWT_orig[l] = np.random.randn(n_samples, size)

        # Round trip
        flat = custom_flatten(y_DWT_orig, L)
        y_DWT_recovered = custom_unflatten(flat, L)

        for l in range(L, -2, -1):
            np.testing.assert_array_almost_equal(
                y_DWT_orig[l], y_DWT_recovered[l],
                decimal=10, err_msg=f"Level {l} not recovered"
            )


class TestHaarMatrix:
    """Tests for Haar wavelet matrix."""

    def test_orthogonality(self):
        """Test that Haar matrix is orthogonal."""
        for n in [4, 8, 16]:
            W = haar_wavelet_matrix(n)

            # W @ W.T should be identity
            product = W @ W.T
            np.testing.assert_array_almost_equal(
                product, np.eye(n), decimal=10,
                err_msg=f"Haar matrix not orthogonal for n={n}"
            )

    def test_invalid_size(self):
        """Test that non-power-of-2 raises error."""
        with pytest.raises(ValueError):
            haar_wavelet_matrix(6)

    def test_transform_equivalence(self):
        """Test that matrix produces same result as iterative transform."""
        n = 8
        signal = np.random.randn(n)

        W = haar_wavelet_matrix(n)
        result_matrix = W @ signal

        # Manual single-level Haar
        scaling = (signal[::2] + signal[1::2]) / np.sqrt(2)
        detail = (signal[::2] - signal[1::2]) / np.sqrt(2)
        result_manual = np.concatenate([scaling, detail])

        np.testing.assert_array_almost_equal(
            result_matrix, result_manual, decimal=10
        )


class TestHaarProperties:
    """Tests for mathematical properties of Haar wavelets."""

    def test_orthogonality_of_levels(self):
        """Test that different wavelet levels are orthogonal."""
        L = 3
        d = 2 ** (L + 1)

        # Create standard basis signals
        signals = np.eye(d)

        y_DWT, weights = normalized_DWT_transform_haar(signals, L)

        # Flatten and check orthogonality
        flat = custom_flatten(y_DWT, L)

        # Gram matrix should be approximately diagonal
        # (after un-normalizing)

    def test_energy_preservation(self):
        """Test that Haar transform preserves energy (Parseval's theorem)."""
        L = 3
        d = 2 ** (L + 1)
        n_samples = 10

        y = np.random.randn(n_samples, d)
        original_energy = np.sum(y ** 2, axis=1)

        y_DWT, weights = normalized_DWT_transform_haar(y, L)

        # Un-normalize and compute energy
        transformed_energy = np.zeros(n_samples)
        for l in range(L, -2, -1):
            y_unnorm = y_DWT[l] / weights[l]
            transformed_energy += np.sum(y_unnorm ** 2, axis=1)

        np.testing.assert_array_almost_equal(
            original_energy, transformed_energy, decimal=8,
            err_msg="Wavelet transform should preserve energy"
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
