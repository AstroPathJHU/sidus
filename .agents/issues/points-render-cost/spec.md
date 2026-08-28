# Points render cost

Status: ready-for-agent

Implement the accepted restructuring from the plotting-review triage's per-show dask
cost decision. The rulings, probe evidence, and out-of-scope boundaries are recorded
in the resolved ticket — read it before starting the implementation ticket:

- [Per-show dask cost](../plotting-review-triage/issues/07-per-show-dask-cost.md)

This effort now holds the canvas fact caching ticket only. The single-pass
colour-column ticket moved to `../colour-fixes/issues/03-colour-column-single-pass.md`
so that all three tickets reworking the shared renderer factory sit under one
dependency graph; the ruling above still owns its decision.

Canvas semantics are fixed by ADR 0006
(`.agents/docs/adr/0006-datashader-canvas-derives-from-element.md`): extent from the
element's own bounds, pixel dimensions from its point density. This effort changes
*when* facts are computed, never what they mean. Vocabulary (renderer, resolved
state, viewport, auto bbox, canvas, plot schema) is in `.agents/CONTEXT.md`.

## Problem Statement

Interactive iteration on a points plot pays for the same lazy computation over and
over. At the design centre — 1–2M points per sample plot, scaling toward 100M cells —
each `show()` walks the full dask graph for facts that cannot have changed:

1. Every render recomputes the element's spatial extent and its filtered point count,
   even when the second `show()` draws exactly the frame the first one drew. The
   renderer already snapshots its frame at build, so both facts are fixed for the
   renderer's lifetime, yet a plain re-show recomputes both.
2. The two facts are computed sequentially rather than together, so even the first
   render pays two full passes where one graph execution would answer both.
3. Every `print(plot)` after a show costs another full pass, because the repr
   recounts the points to estimate its canvas line — the interactive gesture users
   repeat most.

The result is that re-showing and inspecting a plot — the core interactive loop —
costs a multiple of the work the plot actually requires.

## Solution

Canvas facts are computed once per renderer, in one graph execution, and reused for
the renderer's whole life:

1. At first render, the element's extent and its point count come back from a single
   fused compute and are cached on the renderer. Later plain re-shows run only the
   datashader aggregation.
2. `print(plot)` reports the canvas of the frame that is actually drawn, reusing the
   cached count, so post-show prints trigger no dask pass at all.
3. Nothing about canvas *meaning* changes: extent still comes from the element's own
   bounds and pixel dimensions from point density (ADR 0006), and the existing
   invalidation gestures still discard renderers and recompute fresh facts.

## User Stories

1. As a spatial-omics analyst, I want a second plain `show()` of an unchanged points
   plot to run only the datashader aggregation, so that iterating on a large plot
   does not re-walk the whole graph for facts that cannot have changed.
2. As a spatial-omics analyst, I want the first render of a points element to pay one
   graph execution for its extent and point count instead of two, so that the initial
   plot appears sooner at millions of points.
3. As a spatial-omics analyst, I want `print(plot)` after a show to trigger no dask
   computation, so that inspecting a plot is free rather than costing a full pass
   each time.
4. As a spatial-omics analyst, I want the canvas reported by `print(plot)` to
   describe the points actually drawn, so that the printed canvas line agrees with
   what I see on the axes.
5. As a spatial-omics analyst, I want the canvas extent to keep coming from the
   element's own bounds and its pixel dimensions from point density, so that this
   change is invisible in every rendered figure.
6. As a spatial-omics analyst, I want the repr's canvas estimate to keep responding to
   the live plot-context bbox, so that printing after a viewport change still tells
   me about my current view.
7. As a spatial-omics analyst, I want `update_points_style` and `add_points` to keep
   discarding renderers, so that a genuinely changed plot recomputes its facts
   instead of drawing from a stale cache.
8. As a spatial-omics analyst plotting an empty selection, I want the empty path to
   behave exactly as before, so that a selection with no points still draws nothing
   without new errors or extra cost.
9. As a spatial-omics analyst, I want a points element with a partially-null colour
   column to render exactly the pixels it does today, so that the caching change is
   never visible in the figure.
10. As a sidus maintainer, I want the fused bounds-and-count computation to live as an
    explicit entry point on the shared points-bounds helper, so that the plotting
    module does not duplicate the axis-selection and bbox-construction convention.
11. As a sidus maintainer, I want the shared helper's existing signature and behaviour
    preserved for its other caller, so that widening it for plotting cannot disturb
    element-handler bounds resolution.
12. As a sidus maintainer, I want the cached facts kept internal to the render path,
    so that no consumer starts depending on renderer-private state.
13. As a sidus maintainer, I want the no-recompute guarantees pinned through the real
    plot seam, so that a future change reintroducing a per-show pass fails a test
    rather than silently regressing performance.
14. As a sidus maintainer, I want the printed-canvas change covered by a test that
    states the new contract, so that the one user-visible consequence is deliberate
    and documented rather than incidental.

## Implementation Decisions

- **Facts are cached on the renderer, computed at first render.** The datashader
  points renderer computes the element-extent bounds and the filtered point count
  once, on its first render, and reuses them on every later render. Renderers
  snapshot their frame at build (the renderer-lifecycle effort's documented contract)
  and points renderers are deliberately not viewport-dependent — the bbox-delta
  invalidation clears image and label renderers only, because ADR 0006 derives the
  canvas from the element, not the viewport. Both facts are therefore immutable for
  the renderer's lifetime.
- **One fused graph execution, via a widened shared helper.** The count and the
  bounds come back from a single `dd.compute`. The bounds half currently lives in the
  shared points-bounds helper in the spatial utils, which runs its own compute, so
  fusing means the helper gains an explicit fused entry point returning bounds *and*
  row count together. Decision (Ben, 2026-08-25): widen the fence for that one
  helper rather than rebuild its axis-presence handling and bbox construction inside
  the plotting module. The existing function keeps its present signature, return
  type, and behaviour for the element-handler caller; the fused form is additive.
- **The empty-selection short-circuit survives.** Canvas sizing currently computes the
  count first and skips the bounds compute entirely when it is zero, returning a
  degenerate canvas so callers skip drawing. Fusing must not turn that into a bounds
  computation over an empty frame; the zero-count path keeps returning the same
  degenerate result without consuming fused bounds.
- **The repr reports the rendered frame.** Decision (Ben, 2026-08-25): the repr's
  canvas line always uses the count of the frame the render path draws — the
  null-dropped frame — rather than the stored frame it counts today. Accepted
  consequence: for a points element whose colour column contains nulls, the printed
  `canvas_size` changes to describe the points actually drawn. This is the one
  user-visible change in the effort, and it makes the printed value stable across a
  render instead of shifting once the cache fills. Before a first render the repr
  computes that count itself; afterwards it reuses the cached one and computes
  nothing.
- **The repr keeps estimating against the live viewport.** Only the count is shared.
  The repr continues to pass the live plot-context bbox as its bounds and must never
  be fed the cached element bounds — that would collapse the deliberate distinction
  ADR 0006 draws between the render canvas (element extent) and the repr's estimate
  (current view).
- **Invalidation is unchanged.** `update_points_style` and `add_points` still clear
  renderers, and a cleared renderer recomputes fresh facts on its next render. No new
  invalidation gesture is introduced, and no existing one is removed.
- **Canvas semantics are untouched** (ADR 0006): element extent, density-based pixel
  sizing, ascending aggregation ranges, origin-aware extent mapping.
- Root causes only — no downstream guards or compensating recomputation at consuming
  sites. Every verification command goes through `uv run`; warnings are errors in
  pytest.

## Testing Decisions

- A good test asserts **external behaviour at the highest existing seam**: what a real
  `SpatialPlot` computes, draws, and prints — never the renderer's private cache
  attributes or the shape of the fused compute call.
- **Prior art already exists in the spatial-plots suite** for exactly this kind of
  pin: the renderer-lifecycle tests spy on the shared points-bounds helper with
  `mocker.spy` and assert `assert_not_called()` or `call_count == 1` around real
  `show()` calls. New no-recompute pins follow that pattern rather than introducing a
  dask scheduler-start counter — spying the named compute states which pass is being
  avoided, where an anonymous execution counter does not.
- Pins to add, all through `SpatialPlot` → `show()` with the synthetic `mock_sdata`
  fixtures: a second plain `show()` triggers no bounds computation and no point
  count; a `print(plot)` after a show triggers neither; first render computes each
  fact once; `update_points_style` / `add_points` clear the renderer and the next
  show recomputes.
- The printed-canvas contract gets its own pin: for a points element with a
  partially-null colour column, the printed canvas line matches the rendered canvas.
  This is the new behaviour, so the test states it directly rather than pinning the
  old stored-frame count.
- Rendered output must be unchanged: the existing points smoke tests stay green
  untouched, including the empty-selection path.
- The widened shared helper is tested in the spatial-utils suite alongside the
  existing bounds tests: the fused entry point returns the same bounds as the
  existing function plus the row count, and the existing function's own tests stay
  green unmodified.
- Test conventions follow the spatial-plots suite: class-grouped behavioural tests,
  `mock_sdata`-family fixtures, `mocker` rather than `monkeypatch`, parametrization,
  Agg matplotlib backend, synchronous dask, `caplog` on the `sidus` logger for
  logger-routed messages.
- Validation is the narrowest pytest nodes covering the change plus `ruff check` /
  `ruff format --check` on changed files.

## Out of Scope

- The colour-column build passes (null check, discreteness, colour-key uniques) —
  moved to `../colour-fixes/issues/03-colour-column-single-pass.md`, which reworks
  the points renderer factory alongside that effort's other two tickets.
- The draw-order size sort's full unfiltered length per element: handler-owned and
  fixed elsewhere; the element-handler modules are not touched by this effort beyond
  leaving the shared bounds helper's existing behaviour intact.
- Resolve-time element bounds and the `_resolved_consumed` handler rebuild — settled
  by the renderer-lifecycle effort, not here.
- The empty-selection first-partition check, split out as a correctness defect to the
  renderer-lifecycle effort.
- When the plot context's bbox is computed, and the repr's bbox timing generally:
  outside the plotting module's purview per the owning ruling.
- Any change to canvas meaning — extent source, density sizing, aspect handling —
  fixed by ADR 0006.
- Tutorial, notebook, and documentation updates.

## Further Notes

- Verified live against the current source (2026-08-25, spec readiness check): canvas
  sizing computes the point count first and skips the bounds compute when it is zero;
  the repr counts the renderer's stored frame while the render path counts the
  null-dropped, transformed frame, so the two counts diverge exactly when a resolved
  colour column contains nulls; the bbox-delta invalidation clears image and label
  renderers only, leaving points renderers cached across a widening bbox — which is
  what makes the cached element bounds safe.
- The shared points-bounds helper has two production callers: the element handlers and
  the plotting canvas sizing. Only the plotting caller moves to the fused entry point.
- The full decision trail, probe evidence, and per-pass rulings live in the triage map
  at `../plotting-review-triage/map.md` and its resolved ticket 07.

## Amendments (2026-08-27)

Reconciled against the working tree (`8b9ca84`) with Ben; ticket 01 is rewritten to
match.

- **The fused helper entry point landed** (`b49a0df`): the shared bbox helpers
  gained `with_counts` / `column`, returning bounds and a null-dropped count from
  one execution — the "repr reports the rendered frame" decision is satisfied by
  construction.
- **The empty-selection short-circuit decision is superseded** (Ben, 2026-08-27):
  the layer-level gate `b49a0df` introduced runs the fused pass on every access and
  discards it, and fusing at the layer is not fixable — bounds are only correct on
  the transformed frame, and transforming just the bbox is wrong under non-linear
  transforms. The gate is deleted; emptiness is decided in the render path (the
  triage's original seam), an empty selection leaves a draw-nothing renderer, and a
  zero count returns before canvas construction. The zero branch's stale
  `(canvas, extent)` tuple return and the bare `ZeroDivisionError` on zero-area
  extents are fixed by the same restructure.
- **The repr decision is updated to shipped reality**: `'Data Extent'` placeholder
  before a first render; cached rendered-frame facts after; no compute ever on the
  repr path. The "keeps estimating against the live viewport" language is
  superseded — view consistency comes from invalidation, since a spatial-context
  change now clears every layer's renderers (ruling recorded on
  `../renderer-lifecycle-fixes/spec.md`).
- The Further Notes' bbox-delta sentence describes the superseded 2026-08-25
  design; invalidation is as above.
