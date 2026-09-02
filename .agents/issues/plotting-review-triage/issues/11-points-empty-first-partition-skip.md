# Points element skipped when its first partition is empty

Type: grilling
Status: resolved

## Question

Found during ticket 07's eager-pass inventory (2026-08-25). `PointsLayer._get_renderers`
skips building a renderer when the selection looks empty via `panno.head(n=1).empty`
(`_spatial_layers.py:161`). Dask's `head` inspects only the first partition by default,
so this is a false-negative emptiness check: a multi-partition points element whose
first partition is empty but which holds rows in later partitions is silently skipped
from rendering. This is a correctness defect (changes what renders), distinct from
ticket 07's cost question, so it is split out per Ben's 2026-08-25 ruling.

Verify live first (multi-partition fixture, empty partition 0, rows later), then decide
the root-cause fix at the emptiness seam — e.g. a lazy/whole-frame emptiness predicate,
or dropping the pre-check in favor of the render path handling empty frames — matching
the shapes layer's intent (`ganno.empty` at `_spatial_layers.py:129`) without a
downstream guard.

## Answer

Real defect, confirmed live (2026-08-25, fixture-backed probes against the working
tree); fix decided by Ben the same day.

Evidence:

- Identical data and identical `where={"genes": "CD8"}` query render on a
  single-partition `test_points` but are **silently skipped** when the same rows are
  split into two partitions with the CD8 rows only in partition 1 (`renderers=[]`,
  no image drawn). The only signal is dask's accidental
  `UserWarning: Insufficient elements for head`.
- The trigger is realistic: `where`/bbox filters apply lazily per partition
  (`tools/handlers/_annotated.py` `get_annotated_table`), so any multi-partition
  element filtered on a value absent from partition 0 vanishes from the plot.
- With the guard bypassed, the rows-exist case renders correctly with no other
  change — datashader aggregates across partitions fine.
- With the guard bypassed and a selection empty in **all** partitions: the
  with-`column` path is already graceful (`isnull().all()` returns `None`); the
  no-column path crashes at `imshow` with `ValueError: Axis limits cannot be NaN or
  Inf` (NaN bounds from `bbox_from_points_model` on the empty frame).
- Cost facts: `head(1, npartitions=-1)` computes **all** partitions with no early
  exit (verified with a partition-evaluation counter, dask 2026.7.1), and the render
  path already counts every partition anyway (`compute_canvas_size` runs
  `map_partitions(len)`), so any layer-level whole-frame check is a duplicate pass.

Decision — the emptiness seam is the render path, not the layer:

1. Delete the `panno.head(n=1).empty` pre-check in `PointsLayer._get_renderers`
   entirely. Lazy frames have no free emptiness predicate; the layer was claiming
   knowledge it cannot cheaply have.
2. The datashader render path short-circuits zero-point selections — drawing
   nothing instead of producing NaN axis limits — at the seam where partition
   counts are already computed. Net one fewer eager whole-frame pass per show
   (ticket 07 synergy); the accidental dask warning disappears.
3. An empty selection emits a sidus `WARN` naming the element (an all-empty
   selection is almost always user error, e.g. a mistyped gene name). Shapes may
   adopt the same warning later; out of this ticket's scope.
4. Accepted consequence: an element whose no-column selection is empty now appears
   in `viz._points.renderers` with a renderer that draws nothing (the with-column
   empty case keeps returning `None`).

Declined alternatives: (a) repairing the predicate at the layer
(`head(1, npartitions=-1)` or a `map_partitions(len)` count) — correct but
duplicates the render path's count and deepens the ticket-07 eager-pass problem;
(c) computing the count at the layer and threading it into the renderer — single
pass but couples the layer to renderer internals.

Hand-off: the renderer-lifecycle-fixes effort's points-empty-selection ticket (03;
that effort has since completed and its ticket directory was removed), pinning
tests owned by `tests/plotting/test_spatial_plots.py`.

## Comments

- 2026-08-26 (post-implementation): the `head(n=1)` pre-check is gone and the
  multi-partition defect is fixed and pinned. The seam moved once more in the
  2026-08-26 refactor: emptiness is now decided in `PointsLayer._get_renderers` from
  `DatashaderRender.n_points`, and a zero-count selection yields no renderer at all.
  The sidus warning this ruling asked for is **withdrawn** (Ben, 2026-08-26): every
  renderer honours one contract — it plots what it was given — and warning on an empty
  points selection while a geometry selection skips silently split that into two.
  Nothing upstream having raised means there is nothing to plot; non-plotting errors
  belong upstream in the SpatialData harness. `WARN.EMPTY_SELECTION` was deleted.
  Recorded on the renderer-lifecycle-fixes points-empty-selection ticket (since
  removed with that completed effort).
- 2026-08-27 (ruling, Ben): the seam returns to this ticket's original decision —
  points 1, 2, and 4 stand as written (the warning, point 3, stays withdrawn). The
  2026-08-26 layer gate is removed: its count read repeats the fused
  bounds-and-count pass uncached on every access, and the render path is the one
  seam where count and bounds are computable together on the transformed frame. An
  empty selection again leaves a draw-nothing renderer. Recorded on the
  renderer-lifecycle-fixes points-empty-selection ticket (since removed with that
  completed effort); actionable at
  `../../points-render-cost/issues/01-canvas-fact-caching.md`.
