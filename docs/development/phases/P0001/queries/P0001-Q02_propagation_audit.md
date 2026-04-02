# P0001-Q02: Propagation audit for binary-to-arbitrary-tree migration
**Output:** ONE .md file only. First line: `# P0001-Q02: Propagation audit for binary-to-arbitrary-tree migration`
**Save as:** `P0001-Q02_propagation_audit_response.md`
**Attach:** `attachment.zip` containing built doc-site HTML/XML, `design.md`, and supporting source files

## Phase context

**Phase:** P0001 — Arbitrary-tree tensor-network migration  
**Goal:** The repo has a reviewable design for replacing the current binary-tree `WaveletFHT` implementation with an arbitrary-tree tensor-network implementation, while preserving the binary overlap case as a machine-precision regression anchor.  
**This query unblocks:** A concrete blast-radius map, so P0002 does not miss hidden binary assumptions or leave stale binary-only language behind.

## What the packet already shows

The packet already names the main binary surfaces: `tree.py`, `wavelet_fht.py`, `wavelet_fht_sketch.py`, `wavelet_fht_interpolation.py`, `haar.py`, and the current regression tests. The prose pages say binary structure is wired into node indexing, fixed two-child core shapes, message passing, sketch/interpolation builders, and the dyadic Haar layout.

Supporting source files are included in the attachment precisely so you can audit the propagation surface rather than infer it only from prose.

## Questions

### Section 1: Migration blast radius

1. Using the supporting source and tests, enumerate every place where a binary assumption appears and classify each occurrence as:
   - `P0002 absorb now`,
   - `P0003 defer`,
   - `docs/test cleanup only`.
2. For each `P0002 absorb now` item, state whether it changes:
   - data representation,
   - method signature,
   - contraction logic,
   - test fixture shape,
   - documentation wording,
   - all of the above.

### Section 2: Echo locations

3. Suppose the repo adopts a generic child-iteration interface instead of `child(node, 1)` / `child(node, 2)`. Name every source, test, or docs surface in the packet that must change so the repo does not become internally inconsistent.
4. Suppose `WaveletFHT` starts taking an explicit arbitrary-tree specification rather than reconstructing topology from binary indexing rules. What else must change in constructors, tests, docs, and examples?

### Section 3: Migration order

5. Propose one propagation-safe implementation order for P0002. The order should minimize partial states where the code compiles but the design contract is incoherent.
6. Name the top three places where a future agent is most likely to miss a required change, and explain why.

## Output format

- Table: `| file or page | binary assumption | classification | why |`
- Table: `| proposed change | echo locations that must also change |`
- Ordered list: recommended implementation order.
- Flat list: top three likely missed propagation points.

## Ground rules

- Treat the attachment as the complete review packet: built doc-site, `design.md`, and supporting source/test files.
- If a question requires information not in the packet, say so explicitly rather than guessing.
- Concrete recommendations over surveys. One migration order, not several.
- Cite the specific source file, test file, or doc page that supports each propagation claim.
- If the packet misses an obvious supporting file for a claim you want to make, say so explicitly.

## Anti-goals

- Do not propose the final arbitrary-tree API in depth; that is Q03’s main scope.
- Do not spend time on performance tuning.

## Pre-send check

- [x] Read a prompt from the previous phase as a style anchor
- [x] Doc-site rebuilt (`make docs-build` equivalent completed without errors)
- [x] Attachment is current and named `attachment.zip`
- [x] Output path confirmed: `docs/development/phases/P0001/queries/`
- [ ] Self-correction PRUEA call placed on this batch and logged
