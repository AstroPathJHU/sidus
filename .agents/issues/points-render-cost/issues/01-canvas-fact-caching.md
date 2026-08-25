# 01: Cache canvas facts on the renderer at first render

**What to build:** `DatashaderRender.render()` recomputes two per-element facts on
every show: the element-extent bounds (`compute_canvas_size` →
`bbox_from_points_model` on the transformed frame) and the filtered point count
(`map_partitions(len)`), both at `_shapes_styles.py:705-724` via `_get_canvas`
(`_shapes_render.py:227-245`). Both are immutable for the renderer's lifetime —
renderers snapshot their frame at build (renderer-lifecycle ticket 01's documented
contract) — so compute them once at first render in a single fused `dd.compute(...)`
(one graph execution returning xmin/ymin/xmax/ymax and the count), cache them on the
renderer, and reuse on later renders. Steady-state plain re-show for points then
runs only the datashader aggregation.

Ruled boundaries (Ben, 2026-08-25, ticket 07):

- The cached bounds are internal to the render path only. The repr keeps estimating
  canvas size against the live plot-context bbox (`_shapes_render.py:187-189`) —
  never feed cached element bounds to the repr (ADR 0006).
- The repr's canvas estimate MAY reuse the cached count (same frame, identical
  value; e.g. an optional count argument to `compute_canvas_size`). Before a first
  render it computes as today.
- Canvas semantics unchanged: element extent, density sizing (ADR 0006).

**Blocked by:** None (can start immediately).

**Skills:** `sidus-spatial-coordinate-systems`

**Status:** ready-for-agent

- [ ] A second plain `show()` triggers no bounds or count computation for points —
      only the aggregation executes; pinned in the spatial-plots test suite.
- [ ] `print(plot)` after a show triggers no dask pass for the canvas-size line,
      and the displayed value is unchanged.
- [ ] `update_points_style` / `add_points` still clear the renderer, and the next
      show recomputes fresh facts.
- [ ] Rendered output identical before and after (existing smoke tests unchanged).
- [ ] Targeted pytest and ruff pass warnings-clean.
