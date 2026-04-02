# Development

This section exposes the local phase packet for the repo. It is the design-facing surface for migration and planning work, rather than a second copy of the public project overview.

The current active phase is `P0001`, which defines the design and query packet for replacing the binary-tree `WaveletFHT` implementation with an arbitrary-tree tensor-network version. The binary code remains the regression anchor, and the expected overlap standard is machine-precision agreement where the two models coincide.

## Read this when

- the task is phase planning rather than immediate implementation,
- the migration target is `WaveletFHT` rather than only `core/tree.py`,
- you need the design packet that should guide the next research queries.

## Current route

Start with [Phase index](phases/index.md), then read [P0001 design](phases/P0001/design.md).

## Next

Open [Phase index](phases/index.md).

```{toctree}
:maxdepth: 2

phases/index
```
