# 03: Points empty-selection seam

**What to build:** A multi-partition points element renders whenever its selection
holds rows anywhere, regardless of which partitions are empty. The
`panno.head(n=1).empty` pre-check in `PointsLayer._get_renderers` is deleted, not
replaced — no whole-frame emptiness compute moves to the layer. The datashader
render path short-circuits a zero-point selection at the seam where partition
counts are already computed (`compute_canvas_size` already runs
`map_partitions(len)`): it draws nothing instead of producing NaN axis limits, and
emits a sidus warning naming the element so a user who mistyped a filter value
learns why the plot is blank. The with-`column` empty case keeps returning `None`
from the factory; the no-column empty case now leaves a renderer in
`viz._points.renderers` that draws nothing — an accepted consequence. Coordinate
with `.agents/issues/points-render-cost/` (fused first-render compute): the
short-circuit belongs in whichever single pass ends up producing the point count,
so land this after — or inside — that restructure rather than against the current
double compute. Full decision record, evidence, and declined alternatives in the
spec's third linked ticket.

**Blocked by:** None (can start immediately).

**Skills:** `sidus-dataflow-management`, `sidus-exception`

**Status:** done (2026-08-25)

- [x] Identical points data and `where` filter render the same whether the element
      is one partition or two partitions with all matching rows in partition 1
      (the triage probe saw the two-partition case silently skipped), pinned in the
      spatial-plots test suite with visible-alpha assertions.
- [x] A selection empty in every partition draws nothing and does not crash, with
      and without `column` (the no-column case crashed with
      `ValueError: Axis limits cannot be NaN or Inf` when the guard was bypassed).
- [x] The empty-selection warning routes through the sidus warning transport and is
      pinned with `caplog` on logger `sidus`.
- [x] No `head`/`len`/count call is added to `PointsLayer._get_renderers`; resolve
      time gains no new eager pass over the dask frame.
- [x] Targeted pytest and ruff pass warnings-clean.

## Comments

- 2026-08-25 (implementation): the short-circuit landed inside
  `compute_canvas_size`, the pass that produces the point count today — the count
  is computed first, a zero count skips the bounds compute, and
  `DatashaderRender.render()` returns before drawing with a
  `WARN.EMPTY_SELECTION` message on the sidus logger naming the element (renderers
  now carry `element_id`). The points-render-cost fused-compute restructure can
  fold the count into its single `dd.compute` at this same seam.
