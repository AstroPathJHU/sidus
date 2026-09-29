# 04: Classify a points element

**What to build:** `scheme` works on a points element, which cannot be classified at
all today. The style's `resolve_values` method from ticket `01` gains the lazy-frame
branch of the apply: the fit still runs once on the per-render frame's non-null colour
values, which costs one materialization of the column, and the per-observation class
assignment is then applied partition-wise, each value looked up against the memoized
bin edges right-inclusively as mapclassify's own lookup is, with an explicit ordered
categorical dtype of all bin edges. The classified column therefore carries known
categories, so the discrete datashader aggregation reads them from the dtype without a
further pass to discover them, and no classifier object is shipped into the dask graph.

Class boundaries stay a function of the selection's values and the user's parameters
only, never of partition count, element size, or backend choice; the bin edges a points
renderer memoizes equal mapclassify's own fit on the same values. Sidus never substitutes
a sampled classifier on the user's behalf; mapclassify's sampled schemes remain available
by name. As in ticket `01`, nothing outside the per-render frame changes: the handler's
frame is handed over untouched with its dtype intact, the SpatialData element is
untouched, and a re-show reuses the fitted classes rather than refitting.

**Blocked by:** `01` (the classification step, the in-place categorical contract, the
memoized bin edges, and the style options this extends).

**Skills:** `sidus-dataflow-management`, `sidus-pytest-conventions`

**Status:** done

- [x] A scheme'd points element resolves the discrete datashader style and renderer at
      the points factory's renderer-resolution seam, and the frame handed to the
      renderer is the given frame with its colour column's dtype unchanged.
- [x] The datashader renderer draws one image from a classified lazy frame, pinned at
      the renderer seam through a directly constructed renderer holding a points style
      with `scheme` set, and the classified per-render column carries known categories
      equal to every bin edge in bin order.
- [x] Classification of a lazy frame materializes the colour column once, pinned at the
      same seam following the shapes-render suite's existing `mocker.spy` pass-count
      pattern; two renders of one renderer fit once.
- [x] The same values and parameters yield the same bin edges regardless of partition
      count, and those edges equal mapclassify's own fit on the same values.
- [x] The plot-level suite adds only its delta: a scheme'd points plot survives a
      repeated `show()` with the same classification.
- [x] Ticket `01`'s in-memory matrix is not restated here; the points factory and
      datashader renderer are pinned for the lazy path's delta only.
- [x] No edits outside the plotting subpackage; targeted pytest and ruff pass
      warnings-clean, with test data that avoids the tied values that make mapclassify
      warn.

## Comments

- Landed 2026-09-29 as commit `1c0fb6d` on the scheme-classification integration
  branch; the shared digitize-and-clamp helper arrived in `966d10c`.
