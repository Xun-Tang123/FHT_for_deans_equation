# Source tree

## Main package

| Path | Role |
|---|---|
| `src/fht_deans/core/linalg.py` | low-level contractions, rank trimming, compression helpers |
| `src/fht_deans/core/basis.py` | Fourier, Legendre, Hermite basis functions and vector generators |
| `src/fht_deans/core/tree.py` | current binary tree navigation helpers |
| `src/fht_deans/simulation/dean_kawasaki.py` | 1D and 2D Dean-Kawasaki simulation |
| `src/fht_deans/wavelets/haar.py` | Haar DWT, inverse transform, flattening/unflattening |
| `src/fht_deans/tensors/wavelet_fht.py` | `WaveletFHT` evaluation, marginals, and inner products |
| `src/fht_deans/algorithms/wavelet_fht_sketch.py` | sketching-based tensor construction |
| `src/fht_deans/algorithms/wavelet_fht_interpolation.py` | interpolation-based tensor construction |

## Top-level support files

| Path | Role |
|---|---|
| `README.md` | public project overview |
| `DEVELOPER.md` | technical guide and data-structure summary |
| `CONTRIBUTING.md` | contributor workflow |
| `reproduce.sh` | paper reproduction route |
| `run_paper_experiments.py` | top-level experimental runner |

## Tests

| Path | Role |
|---|---|
| `tests/test_core.py` | unit tests for basis, linalg, tree helpers |
| `tests/test_wavelets.py` | Haar-wavelet checks |
| `tests/test_wavelet_fht.py` | tensor/wavelet helper behavior |
| `tests/test_integration.py` | end-to-end pipeline |
| `tests/test_regression.py` | regression against stored references |
| `tests/test_paper_validation.py` | paper-level validation |
| `tests/test_docs_content.py` | structural smoke tests for the doc-site |

## Migration reading order

If the target is arbitrary tree support, read in this order:

1. `core/tree.py`
2. `tensors/wavelet_fht.py`
3. `algorithms/wavelet_fht_sketch.py`
4. `algorithms/wavelet_fht_interpolation.py`
5. `wavelets/haar.py`
6. tests

## Next

Return to [Reference index](index.md), or open [Python API](python-api.rst).
