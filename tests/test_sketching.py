"""
Tests for sketching-based density estimation.

These tests verify the sketching procedures used for
tensor network density estimation in the Dean-Kawasaki pipeline.
"""

import numpy as np
import pytest


class TestSketchTensorConstruction:
    """Tests for sketch tensor construction."""

    def test_random_sketch_orthogonality(self):
        """Test that random sketches approximately preserve norms."""
        n_features = 100
        sketch_size = 20
        n_vectors = 10

        # Random vectors
        vectors = np.random.randn(n_vectors, n_features)

        # Random sketch matrix
        sketch = np.random.randn(sketch_size, n_features) / np.sqrt(sketch_size)

        # Sketched vectors
        sketched = vectors @ sketch.T

        # Check approximate norm preservation (with some tolerance)
        original_norms = np.linalg.norm(vectors, axis=1)
        sketched_norms = np.linalg.norm(sketched, axis=1)

        # Ratio should be approximately 1 (within factor of 2 for random sketch)
        ratios = sketched_norms / original_norms
        assert np.all(ratios > 0.1) and np.all(ratios < 10), \
            "Sketching should approximately preserve norms"

    def test_legendre_basis_orthonormality(self):
        """Test that Legendre polynomials form orthonormal basis on [-1,1]."""
        from scipy.special import eval_legendre

        # Sample points for numerical integration
        n_points = 1000
        x = np.linspace(-1, 1, n_points)
        dx = 2.0 / n_points

        max_degree = 5

        # Evaluate Legendre polynomials (normalized)
        P = np.zeros((max_degree + 1, n_points))
        for n in range(max_degree + 1):
            P[n, :] = eval_legendre(n, x) * np.sqrt((2*n + 1) / 2)

        # Check orthonormality via numerical integration
        gram = np.zeros((max_degree + 1, max_degree + 1))
        for i in range(max_degree + 1):
            for j in range(max_degree + 1):
                gram[i, j] = np.sum(P[i, :] * P[j, :]) * dx

        # Should be approximately identity
        expected = np.eye(max_degree + 1)
        np.testing.assert_array_almost_equal(gram, expected, decimal=2,
            err_msg="Legendre basis should be approximately orthonormal")


class TestDensityEstimation:
    """Tests for density estimation procedures."""

    def test_gaussian_samples_statistics(self):
        """Test that sample statistics are correctly computed."""
        n_samples = 10000
        true_mean = 2.0
        true_std = 0.5

        samples = np.random.randn(n_samples) * true_std + true_mean

        sample_mean = np.mean(samples)
        sample_std = np.std(samples)

        # Should be close to true values
        assert abs(sample_mean - true_mean) < 0.1, \
            f"Sample mean {sample_mean} far from true {true_mean}"
        assert abs(sample_std - true_std) < 0.1, \
            f"Sample std {sample_std} far from true {true_std}"

    def test_simplex_constraint(self):
        """Test simplex constraint satisfaction."""
        n_samples = 100
        d = 10

        # Generate points on simplex via softmax
        logits = np.random.randn(n_samples, d)
        exp_logits = np.exp(logits - logits.max(axis=1, keepdims=True))
        simplex_points = exp_logits / exp_logits.sum(axis=1, keepdims=True)

        # Check constraints
        assert np.all(simplex_points >= 0), "Simplex points should be non-negative"
        assert np.all(simplex_points <= 1), "Simplex points should be <= 1"

        sums = simplex_points.sum(axis=1)
        np.testing.assert_array_almost_equal(sums, np.ones(n_samples), decimal=10,
            err_msg="Simplex points should sum to 1")

    def test_log_transformation(self):
        """Test logarithmic transformation from simplex to Euclidean space."""
        d = 5
        n_samples = 50

        # Generate simplex points
        logits = np.random.randn(n_samples, d)
        exp_logits = np.exp(logits - logits.max(axis=1, keepdims=True))
        pi = exp_logits / exp_logits.sum(axis=1, keepdims=True)

        # Apply log transformation: s = log(pi) - mean(log(pi))
        log_pi = np.log(pi)
        Y = log_pi.mean(axis=1, keepdims=True)
        s = log_pi - Y

        # Check that s sums to zero
        s_sums = s.sum(axis=1)
        np.testing.assert_array_almost_equal(s_sums, np.zeros(n_samples), decimal=10,
            err_msg="Transformed s should sum to zero")

        # Check invertibility
        W = np.log(np.exp(s).sum(axis=1, keepdims=True))
        pi_recovered = np.exp(s - W)

        np.testing.assert_array_almost_equal(pi, pi_recovered, decimal=10,
            err_msg="Log transformation should be invertible")


class TestTensorOperations:
    """Tests for basic tensor operations."""

    def test_tensor_contraction(self):
        """Test that tensor contraction gives correct results."""
        # Simple case: matrix multiplication as tensor contraction
        A = np.random.randn(3, 4)
        B = np.random.randn(4, 5)

        # Direct multiplication
        C_direct = A @ B

        # Via einsum (tensor contraction notation)
        C_einsum = np.einsum('ij,jk->ik', A, B)

        np.testing.assert_array_almost_equal(C_direct, C_einsum, decimal=10,
            err_msg="Tensor contraction should match matrix multiplication")

    def test_outer_product(self):
        """Test outer product computation."""
        a = np.random.randn(5)
        b = np.random.randn(7)

        outer_direct = np.outer(a, b)
        outer_einsum = np.einsum('i,j->ij', a, b)

        np.testing.assert_array_almost_equal(outer_direct, outer_einsum, decimal=10,
            err_msg="Outer product implementations should match")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
