# Points render cost

Status: done

Implement the accepted restructuring from the plotting-review triage's per-show dask
cost decision. The rulings, probe evidence, and out-of-scope boundaries are recorded
in the resolved ticket — read it before working the implementation ticket:

- [Per-show dask cost](../plotting-review-triage/issues/07-per-show-dask-cost.md)

This effort holds the canvas fact caching ticket only. The single-pass colour-column
ticket lives at `../colour-fixes/issues/03-colour-column-single-pass.md`, alongside
that effort's other tickets reworking the shared renderer factory; the ruling above
still owns its decision.

Canvas semantics are fixed by ADR 0006
(`.agents/docs/adr/0006-datashader-canvas-derives-from-element.md`): extent from the
element's own bounds, pixel dimensions from its point density. This effort changes
*when* facts are computed, never what they mean. Vocabulary (renderer, resolved
state, viewport, auto bbox, canvas, plot schema) is in `.agents/CONTEXT.md`.

## Problem Statement

Interactive iteration on a points plot paid for the same lazy computation over and
over. At the design centre — 1–2M points per sample plot, scaling toward 100M cells —
each `show()` walked the full dask graph for facts that could not have changed:

1. Every render recomputed the element's spatial extent and its filtered point count,
   even when the second `show()` drew exactly the frame the first one drew. The
   renderer already snapshots its frame at build, so both facts are fixed for the
   renderer's lifetime, yet a plain re-show recomputed both.
2. The two facts were computed sequentially rather than together, so even the first
   render paid two full passes where one graph execution would answer both.
3. Every `print(plot)` after a show cost another full pass, because the repr recounted
   the points to estimate its canvas line — the interactive gesture users repeat most.

Re-showing and inspecting a plot — the core interactive loop — therefore cost a
multiple of the work the plot actually requires.

## Solution

Canvas facts are computed once per renderer, in one graph execution, and reused for
the renderer's whole life:

1. At first render, the element's extent and its point count come back from a single
   fused compute and are cached on the renderer. Later plain re-shows run only the
   datashader aggregation.
2. `print(plot)` reports the canvas of the frame that is actually drawn, reusing the
   cached facts, so post-show prints trigger no dask pass at all.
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
6. As a spatial-omics analyst, I want a plot whose viewport or coordinate system
   changed to print the canvas of the frame it will now draw, so that the printed
   line never describes a view I have moved away from.
7. As a spatial-omics analyst, I want `update_points_style` and `add_points` to keep
   discarding renderers, so that a genuinely changed plot recomputes its facts
   instead of drawing from a stale cache.
8. As a spatial-omics analyst plotting an empty selection, I want a blank plot rather
   than an error, whether or not I asked for a colour column, so that a selection
   with no points still draws nothing and still prints.
9. As a spatial-omics analyst plotting a single point, or a selection that collapses
   onto one x or y value, I want a plot rather than a `ZeroDivisionError`, so that a
   degenerate extent is an ordinary outcome and not a crash.
10. As a spatial-omics analyst, I want a points element with a partially-null colour
    column to render exactly the pixels it does today, so that the caching change is
    never visible in the figure.
11. As a sidus maintainer, I want the fused bounds-and-count computation to live as an
    explicit entry point on the shared points-bounds helper, so that the plotting
    module does not duplicate the axis-selection and bbox-construction convention.
12. As a sidus maintainer, I want the shared helper's existing signature and behaviour
    preserved for its other caller, so that widening it for plotting cannot disturb
    element-handler bounds resolution.
13. As a sidus maintainer, I want the cached facts kept internal to the render path,
    so that no consumer starts depending on renderer-private state.
14. As a sidus maintainer, I want the no-recompute guarantees pinned at the renderer's
    own seam, so that a future change reintroducing a per-show pass fails a test
    rather than silently regressing performance.
15. As a sidus maintainer, I want the printed-canvas change covered by a test that
    states the new contract, so that the one user-visible consequence is deliberate
    and documented rather than incidental.

## Implementation Decisions

- **Facts are cached on the renderer, computed at first render.** The datashader
  renderer computes the element-extent bounds and the filtered point count once, on
  its first render, and reuses them on every later render. Renderers snapshot their
  frame at build, and a spatial-context change clears every layer's renderers, so both
  facts are immutable for the renderer's lifetime.
- **One fused graph execution, via a widened shared helper.** The count and the bounds
  come back from a single `dd.compute`. The shared points-bounds and shapes-bounds
  helpers carry an additive fused entry point returning bounds *and* row count
  together, filtered to a colour column when one is given. The fence for those two
  helpers was widened deliberately rather than rebuilding their axis-presence handling
  and bbox construction inside the plotting module; their existing signature, return
  type, and behaviour are unchanged for the element-handler caller.
- **Emptiness is decided in the render path.** The bounds half of the fused pass is
  only correct on the transformed frame, and transforming just the bbox is wrong under
  non-linear transforms, so the render path is the one seam where both facts are
  computable together. The points layer therefore builds renderers with no emptiness
  pre-check, an empty selection leaves a draw-nothing renderer behind, and a zero
  count returns before any canvas is built.
- **The repr reads only the cache.** Before a first render it prints the `Data Extent`
  placeholder; afterwards the canvas line derives from the cached extent and count of
  the rendered frame. The repr path never computes. It tracks the current view through
  invalidation — a spatial-context change clears all renderers — not by reading the
  live bbox.
- **The rendered-frame count is satisfied by construction.** The fused pass runs on the
  frame the render path draws — already transformed and null-dropped — so the cached
  count is the drawn frame's without the pass filtering again; the shared helpers' own
  colour-column filter is for callers holding an unfiltered frame. Accepted
  consequence: for a points element whose colour column contains nulls, the printed
  `canvas_size` describes the points actually drawn. This is the one user-visible
  change in the effort, and it makes the printed value stable across a render instead
  of shifting once the cache fills.
- **A cache entry is not proof of a drawable canvas.** An empty selection caches an
  empty bbox and a zero count; the repr's placeholder branch therefore keys on whether
  the cache describes any drawn points, not merely on whether the cache is populated,
  so printing an empty plot never does arithmetic on absent bounds.
- **A degenerate extent is padded, not skipped.** A single point, or a selection
  collapsed onto one x or y, has a zero-width extent that datashader cannot scale onto
  a canvas. Decision (Ben): expand such an extent around its own value rather than
  declining to draw, so the points still appear. The expansion follows the convention
  matplotlib uses for degenerate axis limits — a fixed fraction of the value's
  magnitude, or a small absolute span when the value is zero — implemented locally
  rather than by calling matplotlib's helper, which is deprecated for removal. It
  applies where the cached extent becomes a canvas range and an imshow extent, so both
  agree; the cached extent itself stays the element's own bounds. This does not change
  the extent's *source*, which ADR 0006 fixes to the element, only how a source with
  no width is made drawable.
- **Invalidation is unchanged.** `update_points_style` and `add_points` still clear
  renderers, and a cleared renderer recomputes fresh facts on its next render. No new
  invalidation gesture is introduced, and no existing one is removed.
- **Canvas semantics are untouched** (ADR 0006): element extent, density-based pixel
  sizing, ascending aggregation ranges, origin-aware extent mapping.
- Root causes only — no downstream guards or compensating recomputation at consuming
  sites. Every verification command goes through `uv run`; warnings are errors in
  pytest.

## Testing Decisions

- **Tests sit at the seam of the layer that owns the behaviour**, and reach internal
  seams to get there. The renderer owns fact caching, canvas construction, and the
  repr's canvas line, so its exhaustive matrix lives in the datashader-render suite.
  The points layer owns only what it adds — that it builds a renderer for every
  element without pre-counting — and the shared bbox helpers own the fused entry
  point's own contract. `SpatialPlot` is tested only for its delta: that a real
  show → show → print cycle pays the aggregation and nothing more.
- **Pass counts are pinned by spying the named compute**, following the existing
  spatial-utils bounds tests, which spy the bbox helpers' `dd.compute` and assert
  `call_count == 1`. Spying a named compute states which pass is being avoided where
  an anonymous scheduler-start counter does not. Note that the renderer reaches the
  bbox helpers through a `ClassVar` dispatch dict that captures the function objects
  at class-definition time, so a spy must target the shared module's `dd.compute`
  rather than the helper name the renderer imported.
- Renderer-seam pins: first render computes bounds and count in one execution and
  caches both; a second render and a post-render repr compute nothing; a
  partially-null colour column caches the null-dropped count; an empty selection
  returns before canvas construction, draws nothing, and still prints; a zero-area
  extent renders without a `ZeroDivisionError`.
- Layer-seam pin: an empty points selection leaves a renderer in place and the layer
  computes nothing while building it.
- Shared-helper pins, alongside the existing bounds tests: the fused entry point
  returns the same bounds as the plain call plus the row count, in one execution;
  a colour column restricts both halves to its non-null rows; a selection with no
  matching rows returns an empty bbox and a zero count. The plain call's own tests
  stay green unmodified.
- The printed-canvas contract gets its own pin: for a points element with a
  partially-null colour column, the printed canvas line matches the rendered canvas.
  This is the new behaviour, so the test states it directly rather than pinning the
  old stored-frame count.
- Rendered output must be unchanged: the existing points smoke tests stay green
  untouched, including the empty-selection path.
- Test conventions follow the plotting suites: class-grouped behavioural tests,
  `mock_sdata`-family fixtures, `mocker` rather than `monkeypatch`, parametrization,
  Agg matplotlib backend, synchronous dask, `caplog` on the `sidus` logger for
  logger-routed messages.
- Validation is the narrowest pytest nodes covering the change plus `ruff check` /
  `ruff format --check` on changed files.

## Out of Scope

- The colour-column build passes (null check, discreteness, colour-key uniques) —
  owned by `../colour-fixes/issues/03-colour-column-single-pass.md`, which reworks
  the points renderer factory alongside that effort's other tickets.
- The draw-order size sort's full unfiltered length per element: handler-owned and
  fixed elsewhere; the element-handler modules are not touched by this effort beyond
  leaving the shared bounds helpers' existing behaviour intact.
- Resolve-time element bounds and the handler rebuild after a show — settled by the
  renderer-lifecycle work, not here. Bounds are cached on the shared spatial context
  and computed once per plot.
- When the plot context's bbox is computed, and the repr's bbox timing generally:
  outside the plotting module's purview per the owning ruling.
- Any change to canvas meaning — extent source, density sizing, aspect handling —
  fixed by ADR 0006.
- Tutorial, notebook, and documentation updates.

## Further Notes

- The shared points-bounds and shapes-bounds helpers each have two production callers:
  the element handlers, which take the plain bounds form, and the plotting renderer,
  which takes the fused form through its dispatch dict.
- The full decision trail, probe evidence, and per-pass rulings live in the triage map
  at `../plotting-review-triage/map.md` and its resolved ticket 07.
