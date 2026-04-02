# P0001-Q06: Validation, worked examples, and value evidence
**Output:** ONE .md file only. First line: `# P0001-Q06: Validation, worked examples, and value evidence`
**Save as:** `P0001-Q06_validation_examples_and_value_evidence_response.md`
**Attach:** `attachment.zip` containing built doc-site HTML/XML, `design.md`, and supporting source files

## Phase context

**Phase:** P0001 — Arbitrary-tree tensor-network migration  
**Goal:** The repo has a reviewable design for replacing the current binary-tree `WaveletFHT` implementation with an arbitrary-tree tensor-network implementation, while preserving the binary overlap case as a machine-precision regression anchor.  
**This query unblocks:** The exact evidence contract for saying the migration worked once P0002 is implemented.

## What the packet already shows

The packet already sets a strong evidence standard: where the future arbitrary-tree code overlaps with the current binary model, outputs should match to within machine precision. The current tests exercise binary tree navigation, wavelet flattening assumptions, builder output shape, end-to-end pipeline evaluation, and pipeline reproducibility.

The packet does not yet state exactly which binary-overlap checks, arbitrary-tree fixtures, or worked examples should certify success in P0002. This query is meant to close that gap.

## Questions

### Section 1: Binary-overlap validation contract

1. Define the minimal but sufficient test matrix that would show the arbitrary-tree implementation preserves the current binary behavior to within machine precision. Be concrete about which current behaviors must match:
   - evaluation,
   - upward/downward message passing consequences,
   - inner products or contractions,
   - builder output,
   - end-to-end pipeline behavior,
   - reproducibility where relevant.
2. For each proposed check, recommend a quantitative threshold and justify whether it should be exact equality, machine-precision tolerance, or a looser tolerance.

### Section 2: New fixtures and worked examples

3. What is the smallest useful non-binary fixture set for `P0002`? Recommend 2-4 tree shapes or examples that would prove the implementation is genuinely arbitrary-tree rather than binary code with renamed helpers.
4. Recommend 2-3 worked examples the doc-site should eventually show once implementation lands: at least one binary-overlap example and at least one genuinely non-binary example.

### Section 3: Value evidence

5. What concrete evidence should the repo be able to cite at the end of `P0002` when it claims “functional tensor network over arbitrary trees”?
6. What should still remain out of scope even after that evidence is in place, so the repo does not overclaim?

## Output format

- Table: `| claim to validate | concrete test or artifact | threshold |`
- Table: `| new fixture or example | what it proves | why it is not redundant with the binary case |`
- One short paragraph: recommended value-evidence statement for the end of P0002.
- Flat list: `Still out of scope`.

## Ground rules

- Treat the attachment as the complete review packet: built doc-site, `design.md`, and supporting source/test files.
- If a question requires information not in the packet, say so explicitly rather than guessing.
- Concrete recommendations over surveys. Pick one evidence contract.
- Cite the specific supporting source file or packet page that supports each recommendation.
- Distinguish clearly between “machine-precision binary overlap” and “broader scientific accuracy on future applications.”

## Anti-goals

- Do not propose final paper claims or benchmark campaigns.
- Do not redesign the whole testing framework outside this migration’s needs.

## Pre-send check

- [x] Read a prompt from the previous phase as a style anchor
- [x] Doc-site rebuilt (`make docs-build` equivalent completed without errors)
- [x] Attachment is current and named `attachment.zip`
- [x] Output path confirmed: `docs/development/phases/P0001/queries/`
- [ ] Self-correction PRUEA call placed on this batch and logged
