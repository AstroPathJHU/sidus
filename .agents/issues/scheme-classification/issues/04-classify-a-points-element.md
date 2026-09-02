# 04: Classify a points element

**What to build:** `scheme` works on a points element, which cannot be classified at
all today. The classification step ticket `01` put on the shared renderer-factory base
gains the lazy-frame path: the classifier is fit once on the materialized colour
column, and the per-observation class assignment is then applied through the frame's
own idiom — partition-wise against the fitted class boundaries — so classifying a
large points element costs one materialization rather than a second full pass. The
derived column carries known categories, so the discrete datashader aggregation reads
them from the dtype without a further pass to discover them.

Class boundaries stay a function of the data and the user's parameters only — never of
element size or backend choice. Sidus never substitutes a sampled classifier on the
user's behalf; mapclassify's sampled schemes remain available by name. As in ticket
`01`, the derived column is per-render and non-mutating: the handler's frame and the
SpatialData element are untouched, so repeated `show()` stays stable.

**Blocked by:** `01` (the classification step, the derived-column contract, and the
style options this extends). Ticket `03` of the `colour-fixes` effort casts discrete
points colour columns to known categoricals in the same factory — sequence the edits
to avoid collision.

**Skills:** `sidus-dataflow-management`

**Status:** ready-for-agent

- [ ] A scheme'd points element resolves a renderer and renders — pinned at the points
      factory's renderer-resolution seam, through `resolve_renderer` → `render()`.
- [ ] Classification of a lazy points frame materializes the colour column once —
      pinned at the same seam, following the renderer suite's existing `mocker.spy`
      pass-count pattern.
- [ ] The derived column handed to the renderer carries known categories.
- [ ] The same data and parameters classify identically regardless of element size or
      which backend renders it.
- [ ] The handler's frame and the SpatialData element are unchanged after a renderer
      resolves and renders, pinned at the factory seam; the plot-level suite adds only
      its delta — one pin that a scheme'd points plot survives a repeated `show()`.
- [ ] The points factory is pinned for the lazy path's delta only; ticket `01`'s
      in-memory matrix is not restated here.
- [ ] No edits outside the plotting subpackage; targeted pytest and ruff pass
      warnings-clean.
