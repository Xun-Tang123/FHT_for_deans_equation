# FHT-Deans

## TL;DR

FHT-Deans is a research codebase for functional tensor networks on high-dimensional functions. The current working implementation comes from the paper *Solving the Fokker-Planck equation of discretized Dean-Kawasaki models with functional hierarchical tensor*, so the repo currently combines Dean-Kawasaki simulation, Haar-wavelet preprocessing, sketching/interpolation algorithms, and a wavelet-domain tensor-network class called `WaveletFHT`.

This doc-site has three jobs:

- make the repo readable without reverse-engineering the full source tree,
- make the current binary-tree architecture explicit before `WaveletFHT` is migrated into the arbitrary-tree tensor-network version.
- expose the active phase packet in HTML so planning and design work can be read as part of the repo rather than only from raw markdown.

## What this site covers

The site is organized into four layers:

- **Project pages** explain the repo as a functional-tensor-network codebase, with Dean-Kawasaki as the current application.
- **Agent packet** gives a short reading route for an LLM or human who needs to understand the code quickly.
- **Development pages** expose the active local phase packet for migration work.
- **Reference pages** point directly at the modules that currently carry the tensor-tree logic.

## Start here

**Recommended:** read [About](about.md), then [Architecture](architecture.md), then [Binary-tree model](binary-tree-model.md).

Other useful routes:

- fast reading route for an agent: [llms.txt](llms.txt)
- active phase packet for the arbitrary-tree migration: [Development](development/index.md)
- installation, tests, and build commands: [Getting started](getting-started.md)
- module-level surfaces: [Reference index](reference/index.md)

## Why this matters for the next phase

The present code is built around a dyadic Haar hierarchy and a binary tensor tree. That is not a small implementation detail. It shapes the node indexing, tensor-core shapes, message passing, sketch construction, interpolation routines, and test coverage. The first migration phase is therefore not just “generalize a helper”; it is “turn the current binary `WaveletFHT` implementation into the arbitrary-tree functional tensor network, while preserving the binary case as the machine-precision overlap test.”

This site is meant to make that boundary legible before the code is changed.

## Next

Read [About](about.md), or use [llms.txt](llms.txt) for the compact reading route.

```{toctree}
:maxdepth: 2
:hidden:
:caption: Start Here

about
architecture
binary-tree-model
getting-started
testing
```

```{toctree}
:maxdepth: 2
:hidden:
:caption: Agent Route

llms
```

```{toctree}
:maxdepth: 3
:hidden:
:caption: Development

development/index
```

```{toctree}
:maxdepth: 2
:hidden:
:caption: Reference

reference/index
```
