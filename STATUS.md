# Status

## Project

- Mission: develop functional tensor networks for high-dimensional functions, with the current phase focused on replacing the binary-tree `WaveletFHT` implementation by an arbitrary-tree version while preserving the binary overlap case as a machine-precision regression anchor.

## Active plan index

| Plan key | Phase | Title | State | Depends on | Design doc |
|----------|-------|-------|-------|------------|------------|
| `ttn/A1` | `P0001` | Arbitrary-tree tensor-network migration | active | none | `docs/development/phases/P0001/design.md` |

## Plan A1 — P0001 `7F4A2B` Arbitrary-tree tensor-network migration

**Phase-specific notes:**
- `README.md` is the highest-authority framing surface for this repo. If `STATUS.md`, the phase docs, or the doc-site disagree with it, the other surfaces should be repaired rather than treated as a competing spec.
- The binary implementation is the regression anchor, but the actual migration target is `src/fht_deans/tensors/wavelet_fht.py` becoming the arbitrary-tree tensor-network implementation rather than only widening `core/tree.py`.
- Value evidence is numerical: where the arbitrary-tree code overlaps with the current binary model, outputs should match to within machine precision.
- The local repo does not yet have a full YOLO protocol stack. For this phase, the phase folder plus doc-site are the local route surface, and the YOLO A1 shape is the structural anchor.
- Until this repo has its own prior-phase query set, the local query packet should be written in the same disciplined style as the YOLO phase folders, but grounded in the local code and docs.
- Do not skip the pre-query design-doc gate in this first phase. The gate should at minimum make the phase packet visible in the HTML doc-site, align the design doc with `README.md`, and rerun the doc build plus smoke suite before queries are drafted.

- [x] S0 Read the local planning and framing surfaces in full: `BACKLOG.md`, `BACKLOG_INDEX.md`, `docs/development/phases/P0001/design.md`, `docs/about.md`, `docs/architecture.md`, and `docs/binary-tree-model.md`.
- [x] S1.1 Assess the pre-query design-doc gate for this repo. Decision: run one gate cycle, because the phase packet was not yet visible in the HTML doc-site and the design doc still needed to reflect `README.md` more directly.
- [x] S1.2 Run one pre-query design-doc gate cycle: expose the phase packet in the doc-site, tighten `docs/development/phases/P0001/design.md` so it clearly targets `WaveletFHT` replacement and binary-overlap evidence, then rebuild docs and rerun the smoke suite.
- [x] S1.3 Re-read the gate decision and confirm it is honest. The phase packet now builds into HTML/XML, the smoke suite passes against the expanded packet, and the doc-site no longer hides the active migration design surface.
- [x] S2.0 Read the phase inputs directly from source and tests: `BACKLOG.md`, `docs/development/phases/P0001/gate_retrospective.md`, `docs/development/phases/P0001/pruea-calls.md`, `docs/reference/source-tree.md`, `README.md`, `src/fht_deans/tensors/wavelet_fht.py`, `src/fht_deans/core/tree.py`, `src/fht_deans/algorithms/wavelet_fht_sketch.py`, `src/fht_deans/algorithms/wavelet_fht_interpolation.py`, `src/fht_deans/wavelets/haar.py`, and the binary-regression tests in `tests/test_core.py`, `tests/test_wavelet_fht.py`, and `tests/test_integration.py`.
- [x] S2.1 Select query slots and tighten them so they target the real design boundary: arbitrary-tree functional tensor networks for high-dimensional functions, `WaveletFHT` as the migration object, Dean-Kawasaki as the current application rather than the whole identity, the tree-topology versus dyadic-wavelet boundary, and machine-precision overlap on the binary case as the value evidence.
- [x] S2.2 Rebuild `docs/development/phases/P0001/attachment.zip` from the current local planning surfaces, doc-site packet, and migration-boundary source files.
- [x] S2.3 Write the P0001 queries in chunks and self-correct each chunk against the local goal statement and value-evidence requirement.
- [x] S2.4 Tighten the full batch so the queries cohere as one packet rather than four disconnected prompts.
- [ ] S2.5 Human sends the queries.

**After:** Plan A2 starts when the query responses arrive.

## Last completed

- Doc-site bootstrap and repair: HTML/XML doc-site, build script, and structural smoke tests are in place, and the project pages now reflect the broader functional-tensor-network goal rather than only the old binary Dean-Kawasaki framing.
- Removed the first draft `P0001` query files because they missed the actual migration target.
- Read the local A1 framing packet again and decided not to skip the pre-query design-doc gate for `P0001`.
- Completed one pre-query design-doc gate cycle: the phase packet is now exposed in the HTML doc-site, `P0001/design.md` was tightened around `WaveletFHT` as the migration object, and the expanded doc packet passed the smoke suite.
- Read the migration-boundary source and binary-regression tests directly, so `S2.0` is now complete and the next live step is query-slot selection.
- Rewrote the `P0001` query packet from scratch, exposed it in the doc-site, and built a clean shared `attachment.zip` for the six-query batch.

## Waiting

- None.

## Where to look

- `BACKLOG.md`
- `BACKLOG_INDEX.md`
- `docs/development/phases/P0001/design.md`
- `docs/development/phases/P0001/queries/`
- `docs/binary-tree-model.md`
- `docs/reference/source-tree.md`

Note:
- `docs/development/phases/P0001/queries/` now contains the rewritten six-query packet. The remaining live action in A1 is human sending plus later absorption of the responses.
