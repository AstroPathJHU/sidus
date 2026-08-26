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

**Status:** done

- [x] Through the real `SpatialPlot` → `show()` seam with the synthetic fixtures,
      per-geometry fill RGBA equals outline RGBA for a categorical column with
      non-lexicographic category order, pinned in the spatial-plots test suite.
- [x] Plain string columns keep agreeing (the previously safe case stays safe).
- [x] The boundary normalization covers the fill's full range for both categorical
      and continuous columns; no autoscale from the boundary subset remains.
- [x] Column-coloured boundaries render at the configured edge alpha unchanged,
      pinned through the `SpatialPlot` -> `show()` seam.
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
