# P0001-Q03: API surface and invariants for arbitrary-tree WaveletFHT
**Output:** ONE .md file only. First line: `# P0001-Q03: API surface and invariants for arbitrary-tree WaveletFHT`
**Save as:** `P0001-Q03_api_surface_and_invariants_response.md`
**Attach:** `attachment.zip` containing built doc-site HTML/XML, `design.md`, and supporting source files

## Phase context

**Phase:** P0001 — Arbitrary-tree tensor-network migration  
**Goal:** The repo has a reviewable design for replacing the current binary-tree `WaveletFHT` implementation with an arbitrary-tree tensor-network implementation, while preserving the binary overlap case as a machine-precision regression anchor.  
**This query unblocks:** The concrete Python-level interface and invariants for the new tensor-network object.

## What the packet already shows

The packet says `WaveletFHT` is the migration object, not just a consumer of a better tree helper layer. The current class reconstructs topology through binary indexing rules, assumes `d = 2^(L+1)`, stores cores in a node-keyed dictionary, and uses specialized binary navigation methods inside the class itself.

The packet also says the repo’s broader identity is functional tensor networks for high-dimensional functions, with Dean-Kawasaki as the current application. So the new interface should not lock the code more tightly to the current application than it is already.

## Questions

### Section 1: Public and internal interfaces

1. Propose the Python-level interface for the arbitrary-tree tensor-network object. Be concrete about constructor arguments, required metadata, and what should remain optional.
2. Should the arbitrary-tree topology live as:
   - a separate tree-spec object,
   - metadata embedded in the core dictionary,
   - or a hybrid of the two?
   Recommend one approach and explain why.

### Section 2: Internal invariants

3. List the invariants that should always hold for a valid arbitrary-tree tensor-network instance. Include at least:
   - root/leaf constraints,
   - child ordering or child identity rules,
   - parent/child bond compatibility,
   - binary-specialization requirements,
   - any invariants needed for deterministic evaluation.
4. For each invariant, state whether it should be checked at construction time, lazily at evaluation time, or only in tests.

### Section 3: Backward-compatibility boundary

5. Recommend the compatibility boundary for the current binary code. Should the new interface preserve the existing `WaveletFHT(d, L, deg, c, ...)` constructor shape exactly, wrap it in a compatibility constructor, or break it cleanly in P0002 and keep a separate legacy entrypoint?
6. Give one worked example of what the binary specialization would look like in the recommended interface, and one worked example of a non-binary tree.

## Output format

- One recommendation paragraph.
- Code block: proposed Python signatures or dataclasses.
- Table: `| invariant | why it matters | where to enforce it |`
- Table: `| compatibility option | recommendation | rationale |`
- Two short worked examples: binary case and non-binary case.

## Ground rules

- Treat the attachment as the complete review packet: built doc-site, `design.md`, and supporting source/test files.
- If a question requires information not in the packet, say so explicitly rather than guessing.
- Concrete recommendations over surveys. Pick one interface shape.
- Cite the specific packet page or supporting source file that supports each recommendation.
- If the current tests imply a compatibility requirement that the prose packet understates, flag it.

## Anti-goals

- Do not design the entire implementation of builders.
- Do not propose generalized wavelet families or application-specific APIs.

## Pre-send check

- [x] Read a prompt from the previous phase as a style anchor
- [x] Doc-site rebuilt (`make docs-build` equivalent completed without errors)
- [x] Attachment is current and named `attachment.zip`
- [x] Output path confirmed: `docs/development/phases/P0001/queries/`
- [ ] Self-correction PRUEA call placed on this batch and logged
