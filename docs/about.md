# About FHT-Deans

FHT-Deans is a research codebase for functional tensor networks on high-dimensional functions. The current implementation focuses on a wavelet-based functional hierarchical tensor representation over Haar-wavelet coordinates, with Dean-Kawasaki Fokker-Planck models as the main working application. The main code lives under `src/fht_deans/` and is organized as a small scientific Python package rather than a script collection.

The broader goal is not limited to one application domain. Dean-Kawasaki is the present motivating example and the current numerical pipeline, but the code is being reshaped so the tensor-network layer can support more general function-parameterization problems as well.

## Current working pipeline

The current pipeline has four large stages:

1. simulate discretized Dean-Kawasaki trajectories,
2. map samples into logarithmic coordinates,
3. apply a normalized or whitened Haar transform,
4. construct and evaluate a wavelet-domain tensor network.

The tensor-network stage itself splits into two paths:

- **sketching** for density estimation,
- **interpolation** for observables.

## Current migration goal

The old code works for a very specific binary-tree tensor-network structure. That structure is not just a helper choice. It appears in the node model, tensor-core shapes, message passing, sketch construction, interpolation routines, and parts of the wavelet hierarchy.

The migration goal is therefore concrete: `fht_deans.tensors.wavelet_fht` should cease to be a binary-tree-specific tensor-network implementation and become the arbitrary-tree version of the functional tensor network, with the current binary model retained as the overlapping regression case. Where the old and new models overlap, the numerical outputs should match to within machine precision.

## Package map

| Package | Purpose |
|---|---|
| `fht_deans.simulation` | Dean-Kawasaki simulation and observable helpers for the current application |
| `fht_deans.wavelets` | Haar transform, inverse transform, flattening helpers |
| `fht_deans.core` | linear algebra, basis functions, and tree navigation |
| `fht_deans.algorithms` | sketching and interpolation constructors for `WaveletFHT` |
| `fht_deans.tensors` | the tensor-network implementation; current binary specialization and future arbitrary-tree target |

## Central objects

Three data structures appear throughout the code:

- `y_DWT`: wavelet coefficients keyed by level `L, ..., 0, -1`
- `c`: tensor cores keyed by node tuples `(k, l, node_type)`
- `r`: rank dictionary describing the core shapes to build

The code is readable once those three objects and the node conventions are clear.

## Current limitation

The implementation is not yet a generic tree-tensor package. It is a binary-tree wavelet tensor network specialized to the current FHT-W construction. The migration target is therefore concrete: preserve the working numerical pipeline while replacing the binary-tree assumptions with arbitrary tree structure support, and widen the repo from a Dean-Kawasaki-specific implementation toward a more general functional-tensor-network codebase.

## Next

Read [Architecture](architecture.md) for the end-to-end code map, or go directly to [Binary-tree model](binary-tree-model.md) if the immediate task is migration.
