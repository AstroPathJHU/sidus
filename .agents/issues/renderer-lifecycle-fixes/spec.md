# Renderer lifecycle fixes

Implement the accepted fixes from the 2026-08-25 plotting review triage. The
decisions, evidence, and rejected alternatives are recorded in the triage's resolved
grilling tickets — read the linked ticket before starting an implementation ticket:

- [Repeated-show stability](../plotting-review-triage/issues/01-repeated-show-stability.md):
  pure buffering makes `render()` idempotent; repeated `show()` renders identical
  geometry. Full renderer clears and transform-first were considered and declined.
- [Auto-bbox lifecycle](../plotting-review-triage/issues/02-bbox-lifecycle.md):
  **superseded 2026-08-26.** The triage's bbox-delta-clear ruling was a misread of
  Ben's position and did not land. What landed instead: the resolved `SpatialContext`
  is the single owner of a plot's spatial extent, managed by the element handler and
  merely read by `SpatialPlot`. Read ticket 02 in this effort for the shipped design
  and its open decisions; the triage ticket records only the superseded reasoning.
  Granular per-layer clears remain a designed feature.

Vocabulary (renderer, resolved state, viewport, auto bbox, plot schema) is defined in
`.agents/CONTEXT.md`. Constraints carried over from the triage map: root causes only,
no downstream guards; renderer caches deliberately survive plain re-show; every
verification command goes through `uv run`; warnings are errors in pytest.

## Standing design ruling (Ben, 2026-08-26)

The element handler is the primary spatial context manager. Spatial state — coordinate
system, bbox, element bounds — lives on the resolved `SpatialContext` that the handler
manages; `SpatialPlot` reads it and never caches, keys, or reconciles a copy of it.
Do not add context-management logic to the plotting module to compensate for something
the handler should own; fix it at the handler seam instead. This ruling overrides any
earlier ticket text in this effort or in the triage that puts spatial bookkeeping
inside `SpatialPlot`.

## Post-implementation state (2026-08-26)

The effort's three tickets landed and were then reworked by Ben's bbox-lifecycle
refactor (commit `1ba6826` and follow-ups). All three tickets were re-reviewed against
the working tree on 2026-08-26; two reopened a criterion each:

- Ticket 01 — done. Purity holds. The `show()` snapshot-contract docstring is
  withdrawn (Ben): it landed, then was reverted deliberately because the contract was
  wrong and it put semantics and implementation on a public surface.
- Ticket 02 — rewritten to the shipped context-carrying design, which
  `SpatialPlot._resolve`'s docstring now states directly. Six behaviours are pinned in
  `TestSpatialPlotResolvedContext`; five defects on the reset and deliberate-update
  paths are recorded on the ticket with probe evidence and fix seams.
- Ticket 03 — done. The empty-selection seam moved onto the renderer's cached point
  count. The empty-selection warning is withdrawn (Ben): one renderer contract, not
  two — a renderer plots what it was given, and non-plotting errors belong upstream.

The post-refactor defect sweep — what was fixed, what was withdrawn, and what is still
open — is recorded in `../plotting-review-triage/map.md`.

`.agents/CONTEXT.md`'s *Auto bbox* entry contradicts the shipped contract and needs
updating; see ticket 02.
