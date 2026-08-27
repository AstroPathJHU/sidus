# 03: Points empty-selection seam

**What to build:** A multi-partition points element renders whenever its selection
holds rows anywhere, regardless of which partitions are empty. The
`panno.head(n=1).empty` pre-check in `PointsLayer._get_renderers` is deleted, not
replaced. Emptiness is decided once, from the renderer's own cached point count
(`DatashaderRender.n_points`), and a zero-count selection produces no renderer at
all: `_get_renderers` stores a resolved renderer only when `n_points != 0`. The
with-`column` empty case still returns `None` from the factory (the all-null
`isnull().all()` bail-out). A user who mistyped a filter value gets a blank plot;
whether they also get a sidus warning naming the element is re-opened below. Full
decision record, evidence, and declined alternatives in the spec's third linked
ticket.

**Blocked by:** None (can start immediately).

**Skills:** `sidus-dataflow-management`, `sidus-exception`

**Status:** done (2026-08-26 — warning criterion withdrawn, see Comments)

- [x] Identical points data and `where` filter render the same whether the element
      is one partition or two partitions with all matching rows in partition 1
      (the triage probe saw the two-partition case silently skipped), pinned in the
      spatial-plots test suite with visible-alpha assertions.
- [x] A selection empty in every partition draws nothing and does not crash, with
      and without `column` (the no-column case crashed with
      `ValueError: Axis limits cannot be NaN or Inf` when the guard was bypassed).
- [~] ~~The empty-selection warning routes through the sidus warning transport and
      is pinned with `caplog` on logger `sidus`.~~ **Withdrawn (Ben, 2026-08-26)** —
      the warning is deliberately gone; see Comments for the rationale.
- [x] Emptiness costs no *additional* eager pass: `_get_renderers` reads
      `DatashaderRender.n_points`, the same cached count the render path needs for
      canvas sizing, so the total is one `map_partitions(len)` per element rather
      than the previous `head(1)` plus count. The original wording ("no `len`/count
      call is added to `PointsLayer._get_renderers`") is superseded by the
      2026-08-26 refactor: the count *is* now read at resolve time, deliberately.
- [x] Targeted pytest and ruff pass warnings-clean.

## Comments

- 2026-08-25 (implementation): the short-circuit landed inside
  `compute_canvas_size`, the pass that produces the point count today — the count
  is computed first, a zero count skips the bounds compute, and
  `DatashaderRender.render()` returns before drawing with a
  `WARN.EMPTY_SELECTION` message on the sidus logger naming the element (renderers
  now carry `element_id`). The points-render-cost fused-compute restructure can
  fold the count into its single `dd.compute` at this same seam.
- 2026-08-26 (review of the 2026-08-26 refactor): the seam moved and the warning
  was dropped.
  - **Seam moved, behaviour preserved.** The short-circuit no longer lives inside
    `compute_canvas_size` — that method was deleted with the canvas-fact caching, and
    `DatashaderRender` now owns `n_points` / `_cached_bounds`. `_get_renderers` gates
    on `n_points != 0`, so a zero-point selection leaves **no** renderer in
    `viz._points.renderers`. This reverses the ticket's "accepted consequence" that
    the no-column empty case would leave a draw-nothing renderer behind; the new
    behaviour is cleaner and `test_draws_nothing_when_points_selection_is_empty_with_column`
    pins `not viz._points.renderers`. Recorded as accepted unless Ben says otherwise.
  - **The warning is withdrawn, not regressed (Ben, 2026-08-26).** Every renderer
    should honour the same contract: it plots what it was given. Warning when a points
    selection holds nothing, while a geometry selection skips silently, created two
    contracts for the same situation. If a selection reaches the render path with no
    rows and nothing upstream raised — no missing element, no unresolved selection or
    join — then there is simply nothing to plot, and saying so adds nothing. Errors
    that are not about plotting semantics belong upstream in the rest of the
    SpatialData harness. `test_draws_nothing_and_warns_when_points_selection_is_empty`
    was renamed to `test_draws_nothing_when_points_selection_is_empty` so its name
    matches what it asserts, and `WARN.EMPTY_SELECTION` was deleted from
    `src/sidus/logging/_log_constants.py`. Ticket closed.
  - **Dead branch.** With the gate in `_get_renderers`, the `if self.n_points == 0`
    short-circuit inside `DatashaderRender._get_canvas` (returning a `0x0` canvas and
    a `(0, 0, 0, 0)` extent) is unreachable from the layer path. Keep it as defence
    for direct renderer use, or delete it — but it is currently untested either way.
