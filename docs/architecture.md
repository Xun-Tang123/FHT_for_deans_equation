# Architecture

This page is the quickest high-level map of the repo as it exists now, and of the boundary that the arbitrary-tree migration must cross.

## Current working pipeline

The current end-to-end numerical route is:

1. `fht_deans.simulation.dean_kawasaki` generates trajectories or density snapshots.
2. `samples_to_log_coordinates` maps the density to logarithmic coordinates.
3. `fht_deans.wavelets.haar` computes a multi-level Haar transform.
4. `fht_deans.algorithms.wavelet_fht_sketch` or `fht_deans.algorithms.wavelet_fht_interpolation` constructs tensor cores.
5. `fht_deans.tensors.wavelet_fht.WaveletFHT` evaluates the tensor network, computes marginals, and forms inner products.

That is the current application pipeline, not the full identity of the repo. The broader target is a functional tensor-network codebase for parameterizing high-dimensional functions, with Dean-Kawasaki as the present use case.

## Code surfaces that matter most

| File | Why it matters |
|---|---|
| `src/fht_deans/core/tree.py` | defines parent/child navigation and the current node conventions |
| `src/fht_deans/wavelets/haar.py` | defines the dyadic Haar hierarchy and coefficient layout |
| `src/fht_deans/tensors/wavelet_fht.py` | owns tensor-core interpretation, message passing, evaluation, and inner products; main migration target |
| `src/fht_deans/algorithms/wavelet_fht_sketch.py` | builds cores from samples using randomized sketching |
| `src/fht_deans/algorithms/wavelet_fht_interpolation.py` | builds observable tensors by interpolation |
| `tests/test_integration.py` | shows the full simulation → DWT → sketching → evaluation path |

## Current node model

The wavelet-domain tensor uses 3-tuples `(k, l, node_type)` where:

- `k` is the horizontal position,
- `l` is the level, with `-1` reserved for the root,
- `node_type` is either `'physical'` or `'internal'`.

That convention is simple, but it is tied to a binary hierarchy. The internal node at `(k, l, 'internal')` assumes exactly two children at level `l + 1`, so the node model itself is part of the migration target rather than a neutral container around the tensor network.

## Current tensor-core model

`WaveletFHT` uses three core shapes:

- leaf physical node: `(functional_bond, parent_bond)`
- middle physical node: `(functional_bond, parent_bond, child_bond)`
- internal node: `(parent_bond, child1_bond, child2_bond)`

That last line is the migration pressure point. A generic tree does not have a fixed `child1_bond, child2_bond` pair, so `WaveletFHT` itself must change if the repo is to support arbitrary trees honestly.

## Value evidence for the migration

The binary model is not being discarded as irrelevant legacy code. It is the overlap case that certifies the migration. Where the future arbitrary-tree implementation is specialized back to the current binary setting, the outputs should agree with the present code to within machine precision.

## Repo reading order for migration work

If the task is to migrate from binary to arbitrary trees, the most useful source order is:

1. `core/tree.py`
2. `tensors/wavelet_fht.py`
3. `algorithms/wavelet_fht_sketch.py`
4. `algorithms/wavelet_fht_interpolation.py`
5. `wavelets/haar.py`
6. integration and regression tests

That order moves from topology, to contraction semantics, to constructors, to the dyadic coefficient layout, to behavioral checks. In particular, it makes clear that the migration target is the tensor-network object in `wavelet_fht.py`, not just the tree helper layer.

## Next

Read [Binary-tree model](binary-tree-model.md) for the concrete assumptions that currently block arbitrary-tree support.
