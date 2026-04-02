# Phase index

This page lists the local phase packet that currently structures the repo.

## Active phase

- [P0001 design](P0001/design.md) explains the migration target, design boundary, and A1 output for the arbitrary-tree transition.
- [P0001 query index](P0001/queries/index.md) lists the current A1 design queries built from that design packet.
- [P0001 PRUEA calls](P0001/pruea-calls.md) records design-packet predictions and later query-tightening cycles.
- [P0001 gate retrospective](P0001/gate_retrospective.md) is reserved for the closeout retrospective once the phase is complete.

## Why this matters

The arbitrary-tree migration is not a small helper refactor. The code read so far shows that binary structure is wired into `WaveletFHT`, its builders, and the current Haar layout. The phase packet is therefore part of the working implementation surface: it tells the next agent or human what problem is actually being solved.

## Next

Read [P0001 design](P0001/design.md).

```{toctree}
:maxdepth: 2

P0001/design
P0001/queries/index
P0001/pruea-calls
P0001/gate_retrospective
```
