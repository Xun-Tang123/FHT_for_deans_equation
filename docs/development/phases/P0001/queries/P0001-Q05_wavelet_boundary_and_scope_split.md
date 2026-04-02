# P0001-Q05: Wavelet boundary and scope split
**Output:** ONE .md file only. First line: `# P0001-Q05: Wavelet boundary and scope split`
**Save as:** `P0001-Q05_wavelet_boundary_and_scope_split_response.md`
**Attach:** `attachment.zip` containing built doc-site HTML/XML, `design.md`, and supporting source files

## Phase context

**Phase:** P0001 — Arbitrary-tree tensor-network migration  
**Goal:** The repo has a reviewable design for replacing the current binary-tree `WaveletFHT` implementation with an arbitrary-tree tensor-network implementation, while preserving the binary overlap case as a machine-precision regression anchor.  
**This query unblocks:** The scope boundary between `P0002` arbitrary-tree implementation work and any later hierarchy/redesign phase.

## What the packet already shows

The packet says the current Haar layer is dyadic: `d = 2^(L+1)`, coefficient flattening is dyadic, and the current wavelet layout is already a binary hierarchy before the tensor-network code is called. It also says arbitrary tree topology and arbitrary wavelet hierarchy are related but not identical changes, and that the repo needs to decide whether they move together or in sequence.

Supporting source files include `haar.py`, the builders, and the current tests, so you can inspect where dyadic assumptions are structural and where they are just current application choices.

## Questions

### Section 1: Scope boundary

1. What should `P0002` include if the goal is to make the tensor-network implementation work on arbitrary tree structures without overreaching into a full hierarchy redesign?
2. What should be explicitly deferred to `P0003` or later because it is really a dyadic-wavelet or coefficient-layout redesign rather than tree-topology generalization?

### Section 2: Interface between tensor network and wavelet layer

3. Recommend the cleanest boundary between the arbitrary-tree tensor-network layer and the current Haar preprocessing layer. Should the tensor network consume:
   - a tree plus per-node coordinates,
   - a wavelet-generated tree object,
   - a generic coefficient packet with an external topology spec,
   - or something else?
4. For your recommended boundary, explain how the current binary Haar pipeline would map into it without changing the current numerical meaning.

### Section 3: Risk of wrong scope

5. If the phase draws the boundary too narrowly, what important design risk gets deferred until too late?
6. If the phase draws the boundary too broadly, what implementation risk or schedule risk does that create?

## Output format

- One recommendation paragraph.
- Table: `| concern | include in P0002 | defer to P0003+ | rationale |`
- Table: `| boundary option | recommendation | binary-pipeline fit |`
- Flat list: `Too narrow risk`, `Too broad risk`.

## Ground rules

- Treat the attachment as the complete review packet: built doc-site, `design.md`, and supporting source/test files.
- If a question requires information not in the packet, say so explicitly rather than guessing.
- Concrete recommendations over surveys. Pick one scope split.
- Cite the specific packet page or supporting source file that supports each recommendation.
- If your recommendation depends on a hidden assumption about the future problem class, state it explicitly.

## Anti-goals

- Do not design arbitrary wavelet families in detail.
- Do not propose performance work or benchmarking plans.

## Pre-send check

- [x] Read a prompt from the previous phase as a style anchor
- [x] Doc-site rebuilt (`make docs-build` equivalent completed without errors)
- [x] Attachment is current and named `attachment.zip`
- [x] Output path confirmed: `docs/development/phases/P0001/queries/`
- [ ] Self-correction PRUEA call placed on this batch and logged
