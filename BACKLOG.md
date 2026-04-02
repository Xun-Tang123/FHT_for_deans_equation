# Backlog

## Active

### P0001 — Arbitrary-tree tensor-network migration

Status: active  
Phase folder: `docs/development/phases/P0001/`

Why this phase exists:
The current code works on binary trees and encodes that assumption in tree utilities, tensor cores, builders, and parts of the wavelet layer. Before replacing those files, the repo needs a clear migration design and a query packet that sharpens the hardest architecture decisions.

Value evidence:
Where the new arbitrary-tree code overlaps with the current binary-tree model, it should reproduce the current outputs to within machine precision. The migration only counts as successful if the generalized implementation matches the current binary path at that standard rather than merely looking structurally similar.

Done when:

1. Local planning surfaces exist and point to P0001.
2. The phase folder contains a reviewable design doc and phase notes, plus a rewritten query packet that actually targets the migration.
3. The key design questions are ready for external review: arbitrary-tree functional tensor-network form, `WaveletFHT` replacement path, application/framework boundary, and regression strategy.
4. The binary implementation is named as the explicit regression anchor.
5. The value-evidence standard is explicit: on binary-tree inputs, the future generalized code must match the current implementation to within machine precision.
6. Query responses have been absorbed into the design doc and the implementation order is explicit.
7. The phase is ready to hand off to the implementation plan for the actual arbitrary-tree migration.

Current notes:

- The doc-site is already available and should be treated as the reading packet.
- The existing binary code remains the correctness anchor until new arbitrary-tree fixtures and tests exist.
- The overlap test is numerical, not only structural: binary-tree behavior should be reproduced to within machine precision by the generalized implementation.
- The first draft query files were removed because they did not reflect the true migration target well enough.

## Later

### P0002 — Arbitrary-tree implementation

Blocked on: P0001 design completion.

### P0003 — Wavelet/general-hierarchy follow-up

Blocked on: scope boundary decided in P0001 and implementation outcome from P0002.
