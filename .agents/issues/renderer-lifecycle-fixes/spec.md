# Renderer lifecycle fixes

Implement the accepted fixes from the 2026-08-25 plotting review triage. The
decisions, evidence, and rejected alternatives are recorded in the triage's resolved
grilling tickets — read the linked ticket before starting an implementation ticket:

- [Repeated-show stability](../plotting-review-triage/issues/01-repeated-show-stability.md):
  pure buffering makes `render()` idempotent; repeated `show()` renders identical
  geometry. Full renderer clears and transform-first were considered and declined.
- [Auto-bbox lifecycle](../plotting-review-triage/issues/02-bbox-lifecycle.md):
  a bbox-delta check at the resolve seam clears only the viewport-dependent
  image/labels renderers; granular per-layer clears are a designed feature and stay.
- [Points element skipped when its first partition is empty](../plotting-review-triage/issues/11-points-empty-first-partition-skip.md):
  the layer's `head(n=1)` emptiness pre-check is deleted; the datashader render
  path draws nothing (with a sidus warning) when a selection has zero points.
  Repaired-predicate and threaded-count alternatives were declined.

Vocabulary (renderer, resolved state, viewport, auto bbox, plot schema) is defined in
`.agents/CONTEXT.md`. Constraints carried over from the triage map: root causes only,
no downstream guards; renderer caches deliberately survive plain re-show; every
verification command goes through `uv run`; warnings are errors in pytest.
