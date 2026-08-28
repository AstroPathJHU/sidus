# Per-show dask evaluation cost for points

Type: grilling
Status: resolved
Blocked by: 01, 02

## Question

Each `show()` triggers eager dask passes per points element (`__len__`, `head`,
`isnull().all()`, `map_partitions(len)`, plus the datashader aggregation), and
`_repr_pretty_` recounts partitions on print. At the target scale (>100M cells) these
are repeated full-graph evaluations. Decide: acceptable cost for now (superfluous to
change), or worth restructuring so per-element facts are computed once per resolution?
Blocked on the renderer-lifecycle decisions (repeated-show stability, bbox lifecycle)
because any restructuring should fall out of the lifecycle those tickets settle.

## Answer

Decision (Ben, 2026-08-25): worth restructuring — but the render semantics are
deliberate, so the fix is caching and fusion, not redesign. Baseline evidence from
the in-session probe (100-point fixture, dask scheduler-start counter): steady-state
plain re-show costs 4 full passes per points element regardless of colour column
(resolve-time bounds, canvas extent, canvas count, aggregation); renderer build adds
2 (no column) to 5-6 (numeric column) one-off passes; every post-show print costs 1
(count) after an initial 2. The design centre is interactive iteration at 1-2M
points per sample plot.

Rulings, per pass:

- **Canvas extent and count (per-render)**: semantics are deliberate — canvas
  extent from the element's own bounds, pixel dimensions from point density;
  recorded as ADR 0006 plus a `Canvas` glossary entry in `.agents/CONTEXT.md`. Cost
  fix: compute both once at first render in a single fused `dd.compute`, cached on
  the renderer. The cached bounds are internal-only (never the repr); the repr's
  canvas estimate reuses the cached count (identical value) and keeps estimating
  against the live context bbox. → `.agents/issues/points-render-cost/issues/01`.
- **Colour-column passes at build (null check, nunique, uniques)**: fused
  plotting-locally — null+nunique in one graph execution; discrete columns cast to
  a known categorical before style/cmap resolution so the shared helpers' fast
  paths fire without compute. Implemented together with the colour-fixes effort
  (03/04), cross-referenced both ways.
  → `.agents/issues/colour-fixes/issues/03-colour-column-single-pass.md` (moved;
    see Comments).
- **Draw-order size sort (`_annotated.py:239`, full unfiltered `len` per element)**:
  handler-owned and being fixed elsewhere — out of this effort's scope; the handler
  module is not to be touched.
- **Empty-selection `head(1)` check**: a correctness defect, not a cost item —
  split out as ticket 11 (empty first partition silently skips the element).
- **Resolve-time bounds**: bbox-lifecycle territory, not this ticket. Probe pins
  `_resolved_consumed` behaving as designed (handler rebuilt once after each show:
  consecutive shows re-resolve and re-pay the bounds pass; show → print → show
  reuses). Recorded on `renderer-lifecycle-fixes/issues/02` with a census
  correction (the render canvas never read the context bbox live — repr only) and
  a new cached-element-bounds work item.
- **Repr**: stays otherwise as-is; bbox-computation timing is outside the plotting
  module's purview. Post-show prints become compute-free via the shared count.
- **Render-time categorize passes (unknown-categories `astype`) and the unused
  continuous-column uniques in `tools/_colors.py`**: recorded facts for the
  colour-fixes / upstream efforts, not this ticket.

End state at the target envelope: steady-state re-show = aggregation only (plus the
resolve-time bounds pass owned by the lifecycle effort); colour-column build passes
drop from 3 to 1-2. Hand-off effort: `.agents/issues/points-render-cost/`.

## Comments

- 2026-08-25 (from 01/02 resolution): baseline for this ticket — renderer caches
  survive plain re-show; the full-recompute-per-show design was rejected. Remaining
  eager dask passes here are per-resolution/per-render costs, not cache rebuilds.
- 2026-08-25: the single-pass colour-column ticket moved from
  `points-render-cost` into `colour-fixes` (as ticket 03), so the three tickets
  reworking the shared renderer factory sit under one effort. This ruling still
  owns its decision; ownership of the canvas-fact-caching ticket is unchanged.
- 2026-08-25 (spec readiness check, points-render-cost): this ruling's canvas
  sub-decision assumed the repr and the render path count the same frame ("identical
  value"). They do not — the repr counts the renderer's stored frame, the render path
  counts the null-dropped transformed frame, so the counts diverge whenever a resolved
  colour column contains nulls. Ben ruled the repr should report the rendered frame,
  accepting the printed `canvas_size` change for partially-null colour columns. Also
  ruled: fusing bounds with the count requires an additive fused entry point on the
  shared points-bounds helper, widening this ruling's `src/sidus/plotting/` fence by
  that one helper. Both are recorded in `../../points-render-cost/spec.md`.

- 2026-08-26 (post-implementation): part of this ruling landed inside Ben's
  bbox-lifecycle refactor rather than through the `points-render-cost` hand-off.
  `DatashaderStyle.compute_canvas_size` was deleted; `DatashaderRender` now owns
  `n_points` and `_cached_bounds` and caches both for its lifetime, and the repr reads
  the cached count instead of recounting. Two sub-decisions are **not** satisfied and
  remain work for `points-render-cost/issues/01`: the count and the bounds are still
  two separate `dd.compute` executions rather than one fused pass, and `n_points`
  counts the renderer's stored frame, not the null-dropped frame the render path
  draws — the opposite of the "repr reports the rendered frame" ruling in that
  ticket's comments. The resolve-time bounds sub-decision is moot: bounds are now
  cached on the shared context and computed once per plot.
- 2026-08-27 (reconciliation): both outstanding sub-decisions landed in `b49a0df` —
  the shared bbox helpers gained fused `with_counts` / `column` entry points and
  the count is the null-dropped frame's. The same commit moved the count read to an
  uncached layer gate, re-creating a discarded pass per access; ruled with Ben the
  same day: the gate is deleted and emptiness moves to the render path with the
  facts cached at first render. Consolidated at
  `../../points-render-cost/issues/01-canvas-fact-caching.md`.
