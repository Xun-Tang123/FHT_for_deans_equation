"""
FHT-Deans: Functional Hierarchical Tensor methods for Dean-Kawasaki equations.

This package provides tools for solving the Fokker-Planck equation of discretized
Dean-Kawasaki models using functional hierarchical tensors.

Paper: "Solving the Fokker-Planck equation of discretized Dean-Kawasaki models
        with functional hierarchical tensor"
"""

__version__ = "1.0.0"

from .core.linalg import einsum, compress_custom, trimming_custom, trim_custom
from .core.basis import (
    fourier_function,
    fourier_custom,
    legendre_custom,
    hermite_custom,
)
from .core.tree import parent, child, is_root

__all__ = [
    # Linear algebra
    "einsum",
    "compress_custom",
    "trimming_custom",
    "trim_custom",
    # Basis functions
    "fourier_function",
    "fourier_custom",
    "legendre_custom",
    "hermite_custom",
    # Tree utilities
    "parent",
    "child",
    "is_root",
]
