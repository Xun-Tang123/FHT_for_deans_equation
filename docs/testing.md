# Testing

The repo already has a reasonably clear layered test suite.

## Test layers

| File | Purpose |
|---|---|
| `tests/test_core.py` | core linear algebra, basis utilities, and binary tree navigation |
| `tests/test_wavelets.py` | Haar transform behavior |
| `tests/test_wavelet_fht.py` | tensor and DWT-related helper behavior |
| `tests/test_integration.py` | full pipeline checks |
| `tests/test_regression.py` | stored-reference regression checks |
| `tests/test_paper_validation.py` | paper-level validation against Monte Carlo |
| `tests/test_simulation.py` | Dean-Kawasaki simulation behavior |

## Migration-relevant tests

For the move toward arbitrary trees, the most relevant current tests are:

- `tests/test_core.py`, because it encodes the present left/right child contract,
- `tests/test_wavelet_fht.py`, because it pins tensor-side helper behavior,
- `tests/test_integration.py`, because it checks the full numerical path.

## What is missing today

There is no generic tree contract yet. The current test suite checks that the binary baseline works; it does not yet define what an arbitrary-tree API should guarantee.

That means the migration should add tests early, not after the refactor. Otherwise the binary assumptions will disappear from the source without being replaced by explicit invariants.

## Next

Use [Reference index](reference/index.md) for module-level entrypoints.
