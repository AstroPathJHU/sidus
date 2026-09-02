# 02: Legend label mode for classified columns

**What to build:** A style option that chooses how a classified column's legend reads.
Range mode — the default from ticket `01` — labels each class with its numeric
boundaries, matching geopandas. Class mode labels each class with its bare class id,
for presenting a classification compactly when the ranges are not the point. The mode
selects the category *labels* only: category order, categorical codes, and therefore
every colour any observation receives are identical in both modes, so switching the
mode is a labelling change and never a silent recolouring.

The option is declared and documented on the same shared spatial-object style base
that ticket `01` promoted `scheme` onto, so it applies to shapes and points alike.

**Blocked by:** `01` (the classification step and the derived categorical it labels).

**Skills:** `sidus-documentation`

**Status:** ready-for-agent

- [ ] The legend label mode is a documented, type-hinted style option defaulting to
      ranges — its declaration and default pinned at the shapes-styles seam that owns
      style construction.
- [ ] Class mode produces legend text of bare class ids; range mode produces the class
      boundary text — both read off the axes at the renderer seam, where the geopandas
      legend is actually drawn.
- [ ] For identical data, both modes render identical per-geometry colours — pinned
      directly at the same renderer seam, since this is the contract that makes the
      option safe.
- [ ] No label-mode matrix is added to the plot-level suite; the renderer and style
      seams own it.
- [ ] No edits outside the plotting subpackage; targeted pytest and ruff pass
      warnings-clean.
