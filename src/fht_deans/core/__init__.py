"""
Core utilities for FHT-Deans package.

This module contains consolidated utility functions used across the package:
- linalg: Linear algebra operations (SVD, trimming, einsum)
- basis: Basis function evaluations (Fourier, Legendre, Hermite)
- tree: Tree navigation utilities (parent, child, is_root)
"""

from .linalg import einsum, compress_custom, trimming_custom, trim_custom
from .basis import (
    fourier_function,
    fourier_custom,
    legendre_custom,
    hermite_custom,
    generate_vectors_fourier,
    generate_vectors_legendre,
    average_fourier,
)
from .tree import parent, child, is_root

__all__ = [
    "einsum",
    "compress_custom",
    "trimming_custom",
    "trim_custom",
    "fourier_function",
    "fourier_custom",
    "legendre_custom",
    "hermite_custom",
    "generate_vectors_fourier",
    "generate_vectors_legendre",
    "average_fourier",
    "parent",
    "child",
    "is_root",
]
