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

**Status:** ready-for-agent

- [ ] Through the real `SpatialPlot` → `show()` seam with the synthetic fixtures,
      per-geometry fill RGBA equals outline RGBA for a categorical column with
      non-lexicographic category order, pinned in the spatial-plots test suite.
- [ ] Plain string columns keep agreeing (the previously safe case stays safe).
- [ ] The boundary normalization covers the fill's full range for both categorical
      and continuous columns; no autoscale from the boundary subset remains.
- [ ] Column-coloured boundaries render at the configured edge alpha unchanged.
- [ ] No edits outside the plotting subpackage; targeted pytest and ruff pass
      warnings-clean.
