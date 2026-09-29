# 02: Legend label mode for classified columns

**What to build:** A style option, `scheme_labels`, that chooses how a classified
column's legend reads. Range mode, the `"ranges"` default that ticket `01` delivers,
labels every class with its numeric boundaries, matching geopandas. Class mode,
`"classes"`, labels every class with its bare class id, for presenting a classification
compactly when the ranges are not the point. Both modes pass their labels through the
legend keywords geopandas honours for a categorical column, injected when the geometry
style dumps its backend kwargs rather than by mutating the stored legend keywords, and
both label every class including an empty one. The mode selects the label text only:
category order, categorical codes, and therefore every colour any observation receives
are identical in both modes, so switching the mode is a labelling change and never a
silent recolouring.

The option is declared and documented on the same shared spatial-object style base that
carries `scheme`, so it applies to shapes and points alike. It affects the geopandas
legend only; the datashader backend draws no legend and is out of scope.

**Blocked by:** `01` (the classification step, the fitted range labels it memoizes, and
the kwargs injection it labels through).

**Skills:** `sidus-documentation`, `sidus-pytest-conventions`

**Status:** done

- [x] `scheme_labels` is a documented, type-hinted style option on the shared
      spatial-object style base, defaulting to `"ranges"` and accepting `"classes"`,
      reaching the shapes and points styles alike, pinned at the shapes-styles seam that
      owns style construction, with the chosen labels present in the geopandas kwargs
      dump.
- [x] Class mode produces legend text of bare class ids and range mode produces the
      class boundary text, both read off the axes at the renderer seam, where the
      geopandas legend is drawn, through a directly constructed geometry renderer.
- [x] For identical data, both modes render identical per-geometry RGBA, pinned at the
      same renderer seam, since this is the contract that makes the option safe.
- [x] No label-mode matrix is added to the plot-level suite; the renderer and style
      seams own it.
- [x] No edits outside the plotting subpackage; targeted pytest and ruff pass
      warnings-clean.

## Comments

- Landed 2026-09-29 as commit `3d349c4` on the scheme-classification integration
  branch; range labels bracket-stripped for geopandas parity in `966d10c`.
