# P0001-Q01: Prior-art patterns for arbitrary-tree functional tensor networks
**Output:** ONE .md file only. First line: `# P0001-Q01: Prior-art patterns for arbitrary-tree functional tensor networks`
**Save as:** `P0001-Q01_prior_art_patterns_response.md`
**Attach:** `attachment.zip` containing built doc-site HTML/XML, `design.md`, and supporting source files

## Phase context

**Phase:** P0001 — Arbitrary-tree tensor-network migration  
**Goal:** The repo has a reviewable design for replacing the current binary-tree `WaveletFHT` implementation with an arbitrary-tree tensor-network implementation, while preserving the binary overlap case as a machine-precision regression anchor.  
**This query unblocks:** The architectural choice for the new arbitrary-tree tensor-network object before implementation begins.

## What the packet already shows

The packet says the repo is for functional tensor networks on high-dimensional functions, with Dean-Kawasaki as the current application rather than the whole identity. The current implementation is explicitly binary: `src/fht_deans/tensors/wavelet_fht.py` uses an alternating `physical` / `internal` node model, internal cores with fixed shape `(parent_bond, child1_bond, child2_bond)`, and message passing that unpacks exactly two child messages.

The packet also says the migration target is `WaveletFHT` itself, not only `core/tree.py`. Supporting source files in the attachment include `wavelet_fht.py`, `tree.py`, `wavelet_fht_sketch.py`, `wavelet_fht_interpolation.py`, `haar.py`, and the binary-regression tests.

## Questions

### Section 1: Architectural pattern choice

1. Using the packet and supporting source files, identify 2-4 defensible architectural patterns for an arbitrary-tree functional tensor network that still specialize cleanly back to the current binary implementation. At least one option should preserve the current alternating `physical` / `internal` node model, and at least one option should replace it with a cleaner tree representation.
2. Recommend one pattern. State why it is the best fit for this repo specifically, given that the current code is wavelet-based, builder-heavy, and must preserve the binary case to machine precision.

### Section 2: Core representation and contractions

3. For your recommended pattern, propose the tensor-core representation that should replace the current fixed binary internal core shape. Be concrete about:
   - how a node stores its parent bond and child bonds,
   - how leaves differ from internal nodes,
   - how the binary case embeds into the new representation without an adapter layer that changes numerical meaning.
4. Propose the contraction interface for upward and downward message passing. Give one concrete pseudocode sketch for an upward pass on a variable-arity node and explain how the binary specialization reduces to the current formulas.

### Section 3: Migration consequences

5. If the repo adopts your recommended pattern, what becomes simpler and what becomes harder in:
   - `WaveletFHT` evaluation and inner products,
   - sketch/interpolation builders,
   - future non-Dean-Kawasaki use cases?
6. Name one attractive-looking pattern that you recommend rejecting for this phase, and explain why it would create unnecessary migration risk here.

## Output format

- One short recommendation paragraph.
- Table: `| option | preserve current node model? | binary specialization clean? | builder impact | recommendation |`
- Table: `| node kind | proposed core shape / storage | notes |`
- One pseudocode block for variable-arity upward message passing.
- Flat list: `Adopt`, `Reject`, `Why`.

## Ground rules

- Treat the attachment as the complete review packet: built doc-site, `design.md`, and supporting source/test files.
- If a question requires information not in the packet, say so explicitly rather than guessing.
- Concrete recommendations over surveys. Pick one main architecture.
- For every recommendation, cite the specific packet page or supporting source file that supports it.
- If the supporting source contradicts the prose packet, flag the contradiction explicitly.

## Anti-goals

- Do not design the full implementation diff.
- Do not propose general arbitrary wavelet families; stay focused on the arbitrary-tree tensor-network architecture.

## Pre-send check

- [x] Read a prompt from the previous phase as a style anchor
- [x] Doc-site rebuilt (`make docs-build` equivalent completed without errors)
- [x] Attachment is current and named `attachment.zip`
- [x] Output path confirmed: `docs/development/phases/P0001/queries/`
- [ ] Self-correction PRUEA call placed on this batch and logged
