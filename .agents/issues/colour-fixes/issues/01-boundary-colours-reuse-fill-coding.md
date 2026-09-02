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

**Blocked by:** None (can start immediately).

**Skills:** None

**Status:** done

- [x] Through the real `SpatialPlot` → `show()` seam with the synthetic fixtures,
      per-geometry fill RGBA equals outline RGBA for a categorical column with
      non-lexicographic category order, pinned in the spatial-plots test suite.
- [x] Plain string columns keep agreeing (the previously safe case stays safe).
- [x] The boundary normalization covers the fill's full range for both categorical
      and continuous columns; no autoscale from the boundary subset remains.
- [x] Column-coloured boundaries render at the configured edge alpha unchanged,
      pinned through the `SpatialPlot` -> `show()` seam.
- [x] The **no-column** boundary path still draws.
- [x] The existing shapes-render test pinning the boundary-alpha clamp is deleted.
      Without the `+ 0.1` nudge it still passes while asserting nothing; the edge
      alpha pin above replaces it.
- [x] No edits outside the plotting subpackage; targeted pytest and ruff pass
      warnings-clean.

## Comments

- Implemented. The code review's science axis found two further ways outlines could
  diverge from fills at the same seam, both fixed and pinned in the same class of
  tests: a missing categorical value codes to `-1`, which `Normalize` clipped to the
  first category and outlined a geometry geopandas leaves unfilled; and explicit
  `vmin`/`vmax` kwargs reach the fill through the style's kwargs but not the boundary
  norm. Both sit inside this ticket's "outline colour equals fill colour" contract
  rather than extending it.
- The ticket's contract holds against the current source: the column boundary path
  takes its codes from the column's categorical codes, pins the boundary norm to the
  fill's range, honours explicit `vmin`/`vmax`, skips missing categories, and draws at
  `edgealpha` with no nudge.
- **One item is outstanding.** `vmin` / `vmax` were promoted from loose kwargs to
  declared geometry-style fields and are re-emitted by the style's kwargs, which is
  the coherent home for them given the boundary span reads them off the style. Their
  field docstrings are still the placeholder text `"""vmin"""` / `"""vmax"""` and
  need real ones, to this effort's `sidus-documentation` standard.
- Seam note for any follow-up here: the geometry renderer owns the boundary path, so
  the exhaustive fill-versus-outline matrix belongs in the shapes-render suite. This
  ticket's pins were written at the plot seam instead and are left as they landed; the
  `vmin` / `vmax` docstring item above needs no new test.
- 2026-09-02: the testing guidance moved from highest-public-seam to lowest owning
  seam (`/tdd`), so the pins above were migrated from the spatial-plots suite into
  the shapes-render suite (`tests/plotting/_spatial/test__shapes_render.py`,
  `TestGeometryRendererBoundaryColors`), driven through
  `ShapesRendererFactory.resolve_renderer` → `render()` with the same drawn-RGBA and
  edge-alpha assertions; a probe reintroducing the recoding and the nudge confirmed
  the moved pins still catch both defects. The `vmin` / `vmax` field docstrings are
  written. Nothing on this ticket remains outstanding.
