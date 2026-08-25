# Structural cleanups worth doing

Type: grilling
Status: resolved

## Question

Six judgement-call cleanups surfaced by the review; decide each: implement now,
later, or superfluous.

1. The `ElementRequest`-vs-`handler.get_element` branch repeats in three renderer
   factories (`_images.py:222-234`, `_shapes_render.py:375-390,498-511`) — hoist onto
   `AnnotatedRendererFactory`?
2. `xmin/xmax/ymin/ymax` travel as four floats (`_base_styles.py:405-407`,
   `_images.py:160-179`, `_shapes_render.py:227-236`) though call sites hold a `BBox`
   — accept the bbox object instead?
3. `SpatialPlot._layer_for_element_type` if/elif cascade (`spatial_plots.py:219-232`)
   vs a dict keyed on each layer's declared `ELEMENT_TYPE`.
4. `SpatialObjectStyle.backend: Literal["geopandas","datashader","auto"]` duplicates
   `plotconst.PlotBackend` (`_shapes_styles.py:42`).
5. (from 01/02 resolution) `SpatialPlot._rendered` is overloaded: it gates both the
   post-show ehandler rebuild in `_resolve()` and `reset_axes` in `_update_styles`,
   and never resets to `False` — so every post-show `_repr_pretty_` re-resolves.
   Split "axes contain artists" from "resolved state consumed"?
6. (from 01/02 resolution) `show(ax=...)` with a differently-sized axes does not
   clear the viewport-dependent image/labels renderers, unlike the figsize/dpi path —
   the captured multiscale choice can be stale for the new axes geometry.

## Answer

Items 5 and 6 implemented in-session (Ben, 2026-08-25 — execution exception
recorded in the map Notes); items 1–4 ruled out of scope by Ben.

- Item 5: `SpatialPlot._rendered` no longer gates `_resolve()`. A new
  `_resolved_consumed` flag is set by `show()` and cleared by the rebuild, so the
  resolved state is rebuilt exactly once after each show and post-show
  `_repr_pretty_` reuses it. `_rendered` keeps only the axes-artists meaning
  (gating `reset_axes` in `_update_styles`).
- Item 6: `_update_styles` clears the viewport-dependent image/labels renderers
  when an external `ax` implies a different viewport, mirroring the figsize/dpi
  path. The pixel geometry lives in one place — new `SpatialFigure.viewport_size`
  property; `PlotContext.viewport_size` delegates to it and the new
  `PlotContext.viewport_differs(ax)` compares. A same-geometry external axes keeps
  renderer caches, preserving the ticket-01 cache-survival design. Side effect:
  `SubPlots` (which shows onto subplot axes) now gets per-subplot multiscale
  choices instead of inheriting the standalone-figure choice.
- Pins in `tests/plotting/test_spatial_plots.py`:
  `test_show_consumes_resolved_state_once`,
  `test_show_clears_viewport_renderers_when_external_axes_differ`,
  `test_show_keeps_viewport_renderers_when_external_axes_match`,
  `test_pretty_repr_reuses_resolved_state_after_show`.
- Verified: 60 passed in `tests/plotting/test_spatial_plots.py`, 35 in
  `tests/plotting/_spatial/` (`test__base_styles`, `test__images`,
  `test__show_plots`); `ruff check` and `ruff format --check` clean on the three
  changed files. Full suite not run (targeted runs per repo policy).
- Items 1–4 (factory branch hoist, `BBox` instead of four floats, layer dict vs
  if/elif cascade, backend `Literal` vs `PlotBackend`): ruled beyond this effort
  by Ben; returnable only as a fresh cleanup effort.

## Comments
