"""
Wavelet transform utilities for FHT-Deans.

This module provides Haar wavelet transform operations used for
multi-scale representation of probability densities.
"""

from .haar import (
    normalized_DWT_transform_haar,
    inverse_normalized_DWT_transform_haar,
    whitened_DWT_transform_haar,
    inverse_whitened_DWT_transform_haar,
    custom_flatten,
    custom_unflatten,
)

__all__ = [
    "normalized_DWT_transform_haar",
    "inverse_normalized_DWT_transform_haar",
    "whitened_DWT_transform_haar",
    "inverse_whitened_DWT_transform_haar",
    "custom_flatten",
    "custom_unflatten",
]
