# 19: Renderer keeps the frame's own feature type

**What to build:** Plotting a spots element joined to a per-cell table still styles it
as spots: a key the annotation relation contributes never changes the element's
feature type. The renderer's feature-type scan drops the annotation-only key names of
the element's resolved Join before its unchanged scan, and nothing else in plotting
changes: joined dtypes take the frame-column branches, renderer-side `dropna` stays the
only NaN handling, and no renderer path computes or persists the dask frame. Spec:
Implementation Decisions → Renderer; Testing Decisions seam 7.

**Blocked by:** 18 (handlers annotate through the coordinator).

**Skills:** sidus-dataflow-management, sidus-pytest-conventions

**Status:** ready-for-agent

- [ ] The feature-type scan excludes every `right_on` name of the element's resolved Join
      that is not also in `left_on`, then scans index names and columns against
      `(Annotation, Cell, Spot)` exactly as today; precedence among the frame's own
      columns is unchanged.
- [ ] The renderer resolver fetches the element once and hands its Join to the scan;
      join-free plans, unresolved joins, and the request-only branch scan as today.
- [ ] No dtype normalization is added (a joined categorical keeps its declared
      categories); `dropna` on the resolved column remains the only NaN handling; no
      `compute` or `persist` is introduced.
- [ ] Tests on the shapes renderer factory: a new case on the style-class
      parametrization where the frame key is `spot_id` and a joined `cell_id` arrives
      under a differing-name Join resolves the spots style; the where-only counterpart
      shows a joined `lname` does not trigger the annotation default column.
- [ ] The dtype-parametrized renderer tests still pass on both backends; ruff check and
      format pass; targeted pytest nodes pass with warnings as errors.
