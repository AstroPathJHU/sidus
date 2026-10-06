# Renderer consumption of annotated frames

Type: grilling
Status: open
Blocked by: 07

## Question

The [Handler conversion contract](07-handler-conversion-contract.md) changes what
`ShapesLayer` / `PointsLayer` (`src/sidus/plotting/_spatial/_spatial_layers.py`) receive
from `get_shapes()` / `get_points_tables()` in three ways: label dtypes are preserved
(categorical stays categorical, int stays int), matched rows with NaN labels survive and
`left` joins add NaN rows, and an explicit join with differing key names surfaces both
key columns. Decide whether plotting changes, and record the plotting-side change list
(possibly "none") for the spec:

- `AnnotatedRendererFactory._get_anno_key` (`src/sidus/plotting/_spatial/_shapes_render.py`)
  scans `[index names, columns]` against `(Annotation, Cell, Spot).instance_ids` in that
  order, so a joined `cell_id` column on a spots frame flips the style class to Cell.
  Accept, reorder, or prefer the frame's own key (the resolved `left_on`)?
- Categorical and integer label columns through `_is_discrete`, `_unique_categories`,
  scheme resolution (`SchemeNonNumericColumnError`), and the datashader path: probe
  (`fixture-backed-probe-runs`) that preserved dtypes render as intended and that the
  renderer-side `dropna(subset=[resolved_column])` is the only NaN handling plotting
  needs under both `inner` and `left`.
- Points renderers require a dask frame (datashader computes lazily): confirm no renderer
  path computes early now that the annotated dask path is live.

Feeds [Assemble spec and handoff tickets](08-assemble-spec-and-tickets.md).
