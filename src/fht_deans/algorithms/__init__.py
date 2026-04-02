"""
Algorithms for FHT-Deans.

This module provides sketching and interpolation algorithms:
- wavelet_FHT_sketch: Sketching-based wavelet FHT construction
- wavelet_fht_sketch_interpolation: Interpolation-based construction
"""

from fht_deans.algorithms.wavelet_fht_sketch import wavelet_FHT_sketch
from fht_deans.algorithms.wavelet_fht_interpolation import wavelet_fht_sketch_interpolation

__all__ = [
    "wavelet_FHT_sketch",
    "wavelet_fht_sketch_interpolation",
]
