# P0001 query index

These are the current A1 design queries for the arbitrary-tree migration packet.

## Query set

- [Q01 prior art patterns](P0001-Q01_prior_art_patterns.md)
- [Q02 propagation audit](P0001-Q02_propagation_audit.md)
- [Q03 API surface and invariants](P0001-Q03_api_surface_and_invariants.md)
- [Q04 builder migration and failure modes](P0001-Q04_builder_migration_and_failure_modes.md)
- [Q05 wavelet boundary and scope split](P0001-Q05_wavelet_boundary_and_scope_split.md)
- [Q06 validation, worked examples, and value evidence](P0001-Q06_validation_examples_and_value_evidence.md)

## Recommended send batches

**Batch 1**

- [Q01 prior art patterns](P0001-Q01_prior_art_patterns.md)
- [Q02 propagation audit](P0001-Q02_propagation_audit.md)
- [Q05 wavelet boundary and scope split](P0001-Q05_wavelet_boundary_and_scope_split.md)

**Batch 2**

- [Q03 API surface and invariants](P0001-Q03_api_surface_and_invariants.md)
- [Q04 builder migration and failure modes](P0001-Q04_builder_migration_and_failure_modes.md)
- [Q06 validation, worked examples, and value evidence](P0001-Q06_validation_examples_and_value_evidence.md)

If batch 1 answers arrive before batch 2 is sent, rework batch 2 first so it incorporates any settled scope or architecture decisions.

## Why this matters

The design doc now states the open questions explicitly. This query set turns those open questions into sendable prompts with a shared attachment packet, so the next step is no longer “figure out what to ask,” but “send the packet and absorb the answers.”

## Next

Read [Q01 prior art patterns](P0001-Q01_prior_art_patterns.md), or return to [P0001 design](../design.md).

```{toctree}
:maxdepth: 1

P0001-Q01_prior_art_patterns
P0001-Q02_propagation_audit
P0001-Q03_api_surface_and_invariants
P0001-Q04_builder_migration_and_failure_modes
P0001-Q05_wavelet_boundary_and_scope_split
P0001-Q06_validation_examples_and_value_evidence
```
