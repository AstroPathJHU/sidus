# 01: Cache canvas facts on the renderer at first render

**What to build:** Re-showing an unchanged points plot runs only the datashader
aggregation, printing it costs nothing, and an empty or degenerate selection draws
nothing instead of crashing. The fused bounds-and-count entry points already exist
on the shared bbox helpers (landed `b49a0df`: `with_counts` / `column`, counting
the null-dropped frame). What remains is moving the emptiness decision onto the
render path and caching the fused facts there: the layer-level `n_points` gate in
`PointsLayer._get_renderers` is deleted (its fused pass is discarded on every
access), the renderer is always built, and the first `render()` computes count and
bounds in one fused cached execution on the transformed, null-dropped frame. A
zero-count selection returns before any canvas is built — replacing the zero
branch in `_get_canvas` that still returns the old `(canvas, extent)` tuple where
the caller now expects a bare canvas — and a zero-area extent (single point,
selection collapsed onto one x or y) is guarded instead of raising a bare
`ZeroDivisionError` from datashader.

Ruled boundaries:

- **Emptiness is decided in the render path** (Ben, 2026-08-27, restoring the
  triage's original ruling): the layer builds renderers without any emptiness
  pre-check, and an empty selection leaves a draw-nothing renderer behind. The
  bounds half of the fused pass is only correct on the transformed frame — fusing
  at the layer would force an early transform, and transforming just the bbox is
  wrong under non-linear transforms — so the render path is the one seam where
  both facts are computable together.
- **One fused cached execution.** Count and bounds come from a single `dd.compute`
  at first render and are cached for the renderer's lifetime; no discarded passes,
  no recompute on re-show or print.
- **The repr reads only the cache.** Before a first render it prints the
  `'Data Extent'` placeholder; after, the size derives from the cached extent and
  count of the rendered frame. The repr path never computes. It tracks the current
  view through invalidation — a spatial-context change clears all renderers — not
  by reading the live bbox.
- **The rendered-frame count ruling is satisfied by construction**: the fused pass
  filters by the resolved colour column, so the count is the null-dropped frame's.
- **Canvas semantics unchanged** (ADR 0006): element extent, density sizing,
  ascending aggregation ranges, origin-aware extent mapping.

Owned by the plotting-review triage's per-show dask cost ruling
(`../../plotting-review-triage/issues/07-per-show-dask-cost.md`); the seam ruling
is recorded on
`../../renderer-lifecycle-fixes/issues/03-points-empty-selection-seam.md`. The
colour-column build passes are not this ticket — they remain at
`../../colour-fixes/issues/03-colour-column-single-pass.md`.

**Blocked by:** None (can start immediately).

**Skills:** `sidus-spatial-coordinate-systems`

**Status:** ready-for-agent

- [ ] The `PointsLayer._get_renderers` emptiness gate is deleted; renderers are
      built without any pre-render count, pinned through the `SpatialPlot` →
      `show()` seam following the suite's existing `mocker.spy` pass-count pins.
- [ ] First render computes bounds and count once, in one fused graph execution on
      the transformed, null-dropped frame, cached for the renderer's lifetime.
- [ ] A second plain `show()` and any post-show `print(plot)` trigger no dask pass.
- [ ] An empty selection (with and without `column`, any partition layout) leaves a
      draw-nothing renderer: nothing on the axes, no warning, no crash; the
      `not viz._points.renderers` pins are re-pinned to the renderer-retained
      contract.
- [ ] The `_get_canvas` zero-count tuple branch is gone; zero-count renders return
      before canvas construction.
- [ ] A zero-area extent (single point; selection collapsed onto one x or y)
      renders without a bare `ZeroDivisionError`.
- [ ] `update_points_style` / `add_points` still clear the renderer, and the next
      show recomputes fresh facts.
- [ ] Rendered output identical for non-empty selections; existing points smoke
      tests unchanged.
- [ ] Targeted pytest and ruff pass warnings-clean.

## Comments

- 2026-08-26: this ticket was partially pre-empted by Ben's bbox-lifecycle refactor
  (commit `1ba6826`). Already landed: `DatashaderStyle.compute_canvas_size` deleted;
  `DatashaderRender` owns `n_points` and `_cached_bounds`, both cached for the
  renderer's lifetime; `_get_canvas` reuses them; the repr reads the cached count via
  `_get_canvas_size(plot_context.context.bbox)`, so it keeps estimating against the
  live context bbox and never sees the cached element bounds (that sub-ruling is
  satisfied). Still outstanding, unchanged in intent:
  - **The fused compute.** The count (`map_partitions(len).compute().sum()`) and the
    bounds (`bbox_from_points_model`) are still two separate graph executions, and the
    count runs at *resolve* time now (`PointsLayer._get_renderers` gates on
    `n_points != 0`) while the bounds run at first render. The additive fused entry
    point on the shared points-bounds helper has not been added.
  - **The repr reports the rendered frame.** `n_points` counts `self.data`, the
    renderer's stored frame — not `resolve_data_values()`'s null-dropped frame. For a
    partially-null colour column the canvas is still sized from the stored count, the
    behaviour Ben ruled against. Note this now also feeds the empty-selection gate,
    so changing which frame is counted changes when a renderer is dropped: plan the
    two together with
    `../../renderer-lifecycle-fixes/issues/03-points-empty-selection-seam.md`.
  - **The empty-selection short-circuit** moved out of canvas sizing into
    `_get_renderers`; `_get_canvas`'s zero branch is now unreachable from the layer
    path. Re-read both before planning the fusion.
- 2026-08-27 (re-ruled with Ben): the two outstanding items above landed in
  `b49a0df` — `bbox_from_points_model` / `bbox_from_shapes_model` gained
  `with_counts` / `column` (one fused execution, count filtered to the resolved
  colour column, satisfying the rendered-frame ruling). The same commit moved the
  count read to the layer gate uncached: `_resolve_cache_keys(data=None)` computes
  the fused pass and stores nothing, so every gate access is a discarded full pass
  and a first show pays gate + render. Ruled: delete the gate, decide emptiness in
  `render()`, cache at first render — the ticket body above is rewritten to this
  design. The repr sub-ruling is updated to observed reality: `'Data Extent'`
  placeholder pre-render, cached rendered-frame facts post-render, no compute on
  the repr path; view consistency comes from invalidation (a spatial-context
  change clears all renderers) rather than from passing the live bbox.
