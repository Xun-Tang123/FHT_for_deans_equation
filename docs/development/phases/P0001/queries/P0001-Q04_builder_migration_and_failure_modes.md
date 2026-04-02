# P0001-Q04: Builder migration and failure modes
**Output:** ONE .md file only. First line: `# P0001-Q04: Builder migration and failure modes`
**Save as:** `P0001-Q04_builder_migration_and_failure_modes_response.md`
**Attach:** `attachment.zip` containing built doc-site HTML/XML, `design.md`, and supporting source files

## Phase context

**Phase:** P0001 — Arbitrary-tree tensor-network migration  
**Goal:** The repo has a reviewable design for replacing the current binary-tree `WaveletFHT` implementation with an arbitrary-tree tensor-network implementation, while preserving the binary overlap case as a machine-precision regression anchor.  
**This query unblocks:** The migration design for `wavelet_fht_sketch.py` and `wavelet_fht_interpolation.py`, including what can fail once tree arity is no longer fixed.

## What the packet already shows

The packet says the builders are not passive consumers of tree metadata. They directly call `child(node, 1)` / `child(node, 2)`, build sketch neighborhoods from binary child branches, and solve pseudoinverse systems whose shapes depend on fixed binary assumptions.

The packet also says arbitrary-tree migration is broader than Dean-Kawasaki, so builder design should not bake in binary-only assumptions under new names.

## Questions

### Section 1: Builder redesign

1. Recommend how `wavelet_fht_sketch.py` should express neighborhoods, sketching inputs, and rank dictionaries for arbitrary branching.
2. Recommend how `wavelet_fht_interpolation.py` should express interpolation sketches and pseudoinverse solves for arbitrary branching.

### Section 2: Failure modes

3. Once child count is variable, what are the main failure modes in builder logic? Consider:
   - ambiguous child order,
   - inconsistent child bond dimensions,
   - degenerate nodes with zero or one child,
   - rank dictionaries that no longer match local tensor structure,
   - binary-specialization mismatches.
4. For each failure mode, recommend whether it should be prevented by API design, constructor-time validation, runtime checks, or test coverage.

### Section 3: Implementation strategy

5. Should the builders be rewritten directly against a generic tree interface, or should the phase first introduce binary-compatible helper adapters and then remove them? Pick one strategy and explain why.
6. Give one concrete migration sketch for how a current binary builder step would be generalized to an arbitrary list of children without changing the binary numerical result.

## Output format

- Table: `| builder surface | current binary assumption | recommended arbitrary-tree replacement |`
- Table: `| failure mode | severity | best prevention point |`
- One recommendation paragraph on migration strategy.
- One short pseudocode block for a generalized builder step.

## Ground rules

- Treat the attachment as the complete review packet: built doc-site, `design.md`, and supporting source/test files.
- If a question requires information not in the packet, say so explicitly rather than guessing.
- Concrete recommendations over surveys. Pick one main migration strategy.
- Cite the specific supporting source file and packet page that supports each recommendation.
- If a failure mode depends on an assumption that is not yet explicit in the packet, state that.

## Anti-goals

- Do not design performance optimizations.
- Do not answer the wavelet-boundary question except where it directly constrains builder design; that is Q05’s main scope.

## Pre-send check

- [x] Read a prompt from the previous phase as a style anchor
- [x] Doc-site rebuilt (`make docs-build` equivalent completed without errors)
- [x] Attachment is current and named `attachment.zip`
- [x] Output path confirmed: `docs/development/phases/P0001/queries/`
- [ ] Self-correction PRUEA call placed on this batch and logged
