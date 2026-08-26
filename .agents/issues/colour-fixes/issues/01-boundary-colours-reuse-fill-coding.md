# 01: Boundary colours reuse the fill's coding

**What to build:** Shapes coloured by a discrete column draw every geometry's outline
in the same colour as its fill, for any category order — including pre-categorised
annotation columns whose categories are not lexicographic (e.g. natsorted leiden
clusters). The boundary path takes its codes from the colour column's own categorical
codes (every discrete column is categorical by the time renderers resolve) instead of
independently re-coding from a sorted set of boundary-bearing values, and the boundary
line collection's normalization is pinned to the fill's full range — zero through
`n_categories - 1` for categorical columns, full-column min/max for continuous — never
autoscaled from the boundary subset, so mixed point/polygon elements where a category
has no polygonal members cannot shift the outline scale. Column-coloured boundaries
draw at exactly the configured edge alpha, matching the no-column boundary path; the
unintended `+ 0.1` opacity nudge is removed. Full decision record, including declined
alternatives and the live probe evidence, in the spec's first linked triage ticket.

**Blocked by:** None (can start immediately). Lands as one unit with tickets `02`
and `03` per the spec's coordination decision.

**Skills:** None

**Status:** done — one regression open (2026-08-26, see Comments)

- [x] Through the real `SpatialPlot` → `show()` seam with the synthetic fixtures,
      per-geometry fill RGBA equals outline RGBA for a categorical column with
      non-lexicographic category order, pinned in the spatial-plots test suite.
- [x] Plain string columns keep agreeing (the previously safe case stays safe).
- [x] The boundary normalization covers the fill's full range for both categorical
      and continuous columns; no autoscale from the boundary subset remains.
- [x] Column-coloured boundaries render at the configured edge alpha unchanged,
      pinned through the `SpatialPlot` -> `show()` seam.
- [ ] The **no-column** boundary path still draws. Regressed 2026-08-26 by the
      `to_edge_kwargs` extraction — see Comments; blocks every default polygon plot.
- [x] The existing shapes-render test pinning the boundary-alpha clamp is deleted.
      Without the `+ 0.1` nudge it still passes while asserting nothing; the edge
      alpha pin above replaces it.
- [x] No edits outside the plotting subpackage; targeted pytest and ruff pass
      warnings-clean.

## Comments

- 2026-08-25: implemented. The code review's science axis found
  two further ways outlines could diverge from fills at the same seam, both fixed and
  pinned in the same class of `SpatialPlot` -> `show()` tests: a missing categorical
  value codes to `-1`, which `Normalize` clipped to the first category and outlined a
  geometry geopandas leaves unfilled; and explicit `vmin`/`vmax` kwargs reach the fill
  through the style's kwargs but not the boundary norm. Both sit inside this ticket's
  "outline colour equals fill colour" contract rather than extending it.
- 2026-08-25: landed alone, not as the unit with tickets `02` and `03` that the spec's
  coordination decision calls for — those remain open on this branch.
- 2026-08-26 (review of the 2026-08-26 refactor and follow-ups): the ticket's own
  contract still holds — the column boundary path takes its codes from the column's
  categorical codes, pins `Normalize(*span)` to the fill's range, honours explicit
  `vmin`/`vmax`, skips missing categories, and draws at `edgealpha` with no nudge.
  Three things changed around it:
  - **`vmin` / `vmax` were promoted from loose kwargs to declared `GeomStyle` fields**
    (commits `9067f57`, `37f1669`) and are re-emitted by `GeomStyle.to_kwargs()`. That
    is a wider change than this ticket asked for — it moves two user kwargs onto the
    style's public surface — but it is the coherent home for them given
    `_column_values_and_span` reads `self.style.vmin/vmax`. Recorded as accepted; the
    field docstrings are currently the placeholder text `"""vmin"""` / `"""vmax"""`
    and need real ones (this effort's `sidus-documentation` standard).
  - **`_column_boundaries` now takes `(data, groups, span)`** instead of computing the
    span itself; the caller `_plot_boundaries` computes it. The private-seam test
    `tests/plotting/_spatial/test__shapes_render.py::TestShapesGeomRender::test_skips_boundaries_when_all_geometries_are_points`
    still calls the old one-argument signature and now fails with `TypeError`. The
    spec's testing decision says not to extend the private-seam pattern; updating this
    surviving test to the new signature — or replacing it with a `SpatialPlot` ->
    `show()` pin — is the outstanding work.
  - **The no-column boundary path is broken.** `GeomStyle.to_edge_kwargs()`
    (`_shapes_styles.py`, added in `37f1669`) reads `self.style.edgealpha`,
    `self.style.lw`, `self.style.color`, `self.style.cmap` — but `self` *is* the
    style, which has no `.style` attribute. Every polygon shapes render without a
    colour column raises `AttributeError: 'CellsPolygonGeomStyle' object has no
    attribute 'style'`. Confirmed by fixture-backed probe and by three failing tests
    in `tests/plotting/test_spatial_plots.py`. Fix is `self.` on all four reads.
