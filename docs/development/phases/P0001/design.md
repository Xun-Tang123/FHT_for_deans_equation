# Phase 0001 · `7F4A2B` — Arbitrary-tree tensor-network migration

## Goal

The repo has a clear, reviewable A1 design packet for replacing the current binary-tree `WaveletFHT` implementation with an arbitrary-tree tensor-network implementation. The design should be good enough to support a research-query packet, separate tree-topology generalization from dyadic-wavelet assumptions, preserve the current binary model as the regression anchor, and state the tests and doc-site surfaces that must exist before implementation starts.

## Authoritative framing

- `README.md` is the highest-authority overview of the repo. The design doc should follow its framing: this is a repo for functional tensor networks on high-dimensional functions, with Dean-Kawasaki as the current application rather than the whole identity.
- The migration target is the tensor-network object in `src/fht_deans/tensors/wavelet_fht.py`. `src/fht_deans/core/tree.py` is one boundary file, not the whole problem.
- Value evidence is numerical. In the overlapping binary case, the future arbitrary-tree implementation should reproduce the current outputs to within machine precision.

## Decisions

### Current boundary

| Decision | Rationale | Source |
|----------|-----------|--------|
| Treat `src/fht_deans/tensors/wavelet_fht.py` as the main migration object | The current node model, core shapes, upward/downward message passing, and contraction formulas all assume arity two. Arbitrary-tree support is not honest unless this object changes. | Local code reading |
| Treat `src/fht_deans/core/tree.py` as one migration boundary, not the whole migration | Parent/child lookup and indexing are concentrated there, but the same binary structure reappears inside `WaveletFHT` and the constructor algorithms. | Local code reading |
| Keep the current binary path as the first regression anchor | The existing code and tests define working behavior on binary trees. Generalization should preserve that behavior in the overlap case instead of replacing it blindly. | Local code reading |
| Separate repo identity from current application | Dean-Kawasaki motivates the present pipeline, but the project goal is broader: functional tensor networks for high-dimensional functions. | `README.md` |

### Phase split

| Decision | Rationale | Source |
|----------|-----------|--------|
| P0001 is a design-and-query phase, not the implementation phase | The immediate need is a stable design packet and research query set for the migration, not premature source replacement. | Human direction |
| Run a real pre-query design-doc gate | Because this is the first local phase, the design packet should be visible in the HTML doc-site and survive a doc build plus smoke pass before query drafting starts. | Human direction + local doc-site state |
| Separate tree-topology generalization from wavelet-hierarchy redesign | The current Haar layer assumes a dyadic hierarchy. Arbitrary tree topology and arbitrary wavelet indexing are related but not identical changes, and the query packet should test whether they should move together or in sequence. | Local code reading |
| Use the doc-site as the human/LLM reading packet | The HTML doc-site is the easiest way to make the repo legible quickly. The phase packet should therefore live in the public build rather than remaining a hidden markdown corner. | Human direction + local doc-site state |

## Public surface

| Name | Kind | Change |
|------|------|--------|
| `STATUS.md` | planning surface | Defines the active A1 route for P0001 inside the local repo |
| `BACKLOG.md` | planning surface | Records the P0001 phase goal and done-when clause locally |
| `BACKLOG_INDEX.md` | planning surface | Gives the lightweight phase index for the local repo |
| `docs/development/index.md` | doc-site route | Exposes the development packet in the HTML site |
| `docs/development/phases/index.md` | doc-site route | Exposes the current phase packet in the HTML site |
| `docs/development/phases/P0001/design.md` | phase design | Defines the migration target, sequence, and validation contract |
| `docs/development/phases/P0001/queries/` | phase queries | Reserved for the rewritten A1 query prompts that actually match the migration target |
| `docs/development/phases/P0001/pruea-calls.md` | phase notes | Records PRUEA-call predictions and later cycle history |
| `docs/development/phases/P0001/gate_retrospective.md` | phase notes | Holds the eventual gate retrospective once the phase is closed |

## Implementation sequence

1. **Pre-query design-doc gate** — make the phase packet visible in the HTML doc-site, align the design language with `README.md`, rebuild docs, and rerun smoke. Requires: nothing.
2. **Migration-boundary read** — inventory the binary assumptions in `WaveletFHT`, `tree.py`, the sketch/interpolation builders, the Haar layer, and the current regression tests. Requires: step 1.
3. **Arbitrary-tree design questions** — decide what the arbitrary-tree tensor-network object must look like: tree API, node/index model, variable-arity core representation, and message-passing semantics. Requires: step 2.
4. **Scope split** — decide which parts belong to topology generalization now and which parts are really dyadic-wavelet or coefficient-layout redesign. Requires: step 3.
5. **Validation design** — define binary-overlap tests, new arbitrary-tree fixtures, and the implementation evidence expected in `P0002`. Requires: steps 2-4.
6. **Query packet handoff** — write the A1 research queries and attachment packet so the remaining design uncertainties can be answered externally before implementation. Requires: steps 3-5.

## Questions the query packet must settle

1. **Tree representation** — should the arbitrary-tree tensor network keep the current alternating `physical`/`internal` node model, or replace it with a cleaner representation that still specializes back to the binary case?
2. **Variable-arity cores** — what tensor-core layout and contraction interface should replace the current fixed `(parent_bond, child1_bond, child2_bond)` convention inside `WaveletFHT`?
3. **Message passing** — how should upward and downward messages be represented when a node can have an arbitrary number of children, and what binary specialization should certify equivalence to the current formulas?
4. **Builder migration** — how should `wavelet_fht_sketch.py` and `wavelet_fht_interpolation.py` express neighborhoods, sketching, and pseudoinverse solves once `child(node, 1)` / `child(node, 2)` is no longer the governing pattern?
5. **Wavelet boundary** — which parts of the current dyadic Haar coefficient layout should remain fixed in `P0002`, and which parts should be deferred to a later hierarchy-redesign phase?
6. **Validation contract** — what exact binary-overlap checks should certify that the future arbitrary-tree implementation matches the current code to within machine precision?

## Validation

| Claim | Evidence | Method | Pass criterion |
|-------|----------|--------|---------------|
| The design packet matches repo framing | `README.md` + design doc + doc-site | Inspection | The repo is described as functional tensor networks for high-dimensional functions, with Dean-Kawasaki named as the current application |
| The migration target is explicit | Design doc + query packet | Inspection | `WaveletFHT` is named as the migration object, `tree.py` is named as a boundary file, and deferred scope is stated without ambiguity |
| The binary assumptions are fully inventoried | Code read + design doc + query packet | Inspection | Every known binary-only module is named and assigned a migration role |
| The implementation order is defensible | Design doc sequence | Inspection | Each step has a clear dependency and output |
| The future implementation will be testable | Test plan section + query packet | Inspection | Binary-overlap tests and arbitrary-tree fixtures are both named |
| The design-doc gate is real | Built HTML/XML docs + smoke output | Inspection + test run | The phase packet is visible in the doc-site and the smoke suite passes after the gate cycle |

## Test milestones

### Unit

- [ ] Binary assumptions in `tree.py`, `wavelet_fht.py`, builders, and tests are all named.
- [ ] Proposed arbitrary-tree API is specific enough to review without reading code between the lines.

### Integration

- [x] Development pages build and are visible in the HTML doc-site.
- [x] The pre-query design-doc gate has run once without being skipped.
- [x] Query set has been rewritten and is complete enough to settle topology, tensor-core, and testing decisions.
- [ ] Design doc distinguishes topology migration from wavelet-hierarchy redesign.

### Gate-ready

- [x] The phase folder contains the design doc, query prompts, and PRUEA-call notes.
- [x] The doc-site points cleanly to this phase folder as the planning surface for the migration.
- [x] `README.md` framing and design-doc framing agree.

## Acceptance criteria

1. The local planning surfaces (`STATUS.md`, `BACKLOG.md`, `BACKLOG_INDEX.md`) exist and point to P0001 *(done)*.
2. The phase folder exists and is structured for A1 work *(done)*.
3. The phase packet is visible in the HTML doc-site and passes the pre-query design-doc gate *(done)*.
4. The key design questions are broken into sendable query prompts *(done)*.
5. The binary baseline is treated as an explicit regression anchor *(done)*.
6. Query responses are absorbed into the design doc and the open migration decisions are tightened *(remaining)*.
7. The implementation/test handoff is explicit enough to promote into the next active plan *(remaining)*.

## Not in scope

- **Replacing the tensor-network implementation** — implementation comes after the design packet is tightened.
- **General arbitrary wavelet families** — this phase only identifies whether the current Haar layer blocks arbitrary trees.
- **Performance claims** — correctness and architecture come first.
