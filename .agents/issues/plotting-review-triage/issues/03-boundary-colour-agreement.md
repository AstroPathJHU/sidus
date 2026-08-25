# Boundary colours agree with fill colours

Type: grilling
Status: open

## Question

`ShapesGeomRender._column_boundaries` (`_shapes_render.py:90-127`) rebuilds
string-category codes from `sorted(set(colors))` over only the geometries with
non-empty boundaries, while fills are coloured by the column's categorical codes. For
non-lexicographic category order an outline can take another category's colour (probe,
2026-08-25 session: categories `['z','a','m']` → fill and outline colours permuted per
cell). Confirm live; if real, the source is the independent re-coding rather than
reusing the fill's category codes and normalization — decide implement vs superfluous.
Side detail to settle in passing: boundaries draw with
`alpha=min(1.0, edgealpha + 0.1)` — is the `+ 0.1` intended?

## Comments
