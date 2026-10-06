# Renderer consumption of annotated frames

Type: grilling
Status: resolved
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

## Answer

Resolved 2026-10-06 (grilling round 1). Plotting-side change list for the spec: one code
change and three recorded non-changes.

### 1. Feature-type scan excludes annotation-only keys (code change)

`AnnotatedRendererFactory._get_anno_key` keeps its `(Annotation, Cell, Spot)` scan over
`[index names, columns]` but first drops the annotation-only key names: every `right_on`
name of the element's resolved Join that is not also in `left_on`. Precedence among the
frame's own columns is unchanged, so a spots frame joined to a per-cell table stays Spots,
and a cell frame that already carries a `spot_id` column stays Cells whichever side it
joins on. Join-free plans and unresolved joins (the `ElementRequest` branch; prebuilt IR
without a binding) scan exactly as today. `_resolve_renderer` fetches the element once (it
already does so in `_update_style`) and hands the Join to the scan. Elements carry no
feature type anywhere in `src`, so the scan stays the only source of the style class; the
rule lives there and not on the element.

Rejected: preferring `left_on` outright (flips a cell frame joined on its own `spot_id`
column to Spots); reordering the scan (no principled order — every order loses the
symmetric case); accepting the flip.

Tests: one new case on `test_resolves_the_style_class_when_shape_id_columns_vary` (frame
key `spot_id`, joined `cell_id` under a differing-name Join → `SpotsGeomStyle`), plus the
where-only counterpart showing a joined `lname` does not trigger the Annotation default
column in `_resolve_column`.

### 2. Dtype preservation converges on the frame-column paths (no change)

A joined label keeps its table dtype and lands in a branch the renderer already exercises
for frame columns (int, string, categorical, bool; pandas and dask). No renderer-side
normalization; in particular a joined categorical is **not** narrowed to its present
categories — `to_category` keeps the declared categories so the color span matches
categorical frame columns (the outline/fill behavior the renderer tests pin). Visible
deltas, recorded as intended: integer legend labels read `1` not `1.0`; a categorical
label's colors span its declared categories; under `left`, integer labels become float by
ordinary merge rules. Pandas 3 `str` and object dtypes are both discrete by dtype, so
string labels are unaffected.

### 3. Renderer-side `dropna` stays the only NaN handling (no change)

Both renderers drop NaN label rows in `resolve_data_values` before bounds, scheme fitting,
category discovery, and aggregation; `_validate_column` discovers categories with
`dropna=True` and returns no renderer when every label is null (element skipped, as
today). Matched-but-NaN rows under `inner` and unmatched rows under `left` therefore never
reach a draw call. Consequence recorded for the spec: with a color column, `left` draws
exactly what `inner` draws; `left` is visible in plotting only on a where-only annotation
side, where it is the no-op filter. Drawing unmatched rows in a missing color is ruled out
of scope (map).

### 4. Dask path: no early compute, no persist (no change)

No renderer path materializes the frame: `dropna`, the coordinate transform,
`astype(category)`, scheme classification (`map_partitions`), and colormap resolution are
lazy (the `compute` calls in `tools/_colors.py` belong to the image-only normalizers).
The render runs three to four reductions, each re-executing the handler graph including
the merge: `_validate_column` (capped unique values or `notnull().any()`),
`_resolve_cache_keys` (one `dd.compute` of bounds plus count), `_fit_scheme` (full column,
scheme only), and datashader's own aggregation. Accepted as the status-quo pattern; no
`persist()` in the handler or renderer this effort. Constraint handed to the dask merge
strategy through the map Notes: the merge must be cheap to re-execute (no global shuffle).

### Unchanged

`ShapesLayer` / `PointsLayer`, `_resolve_column`, `_validate_column`, `_resolve_backend`,
every style class, and datashader aggregation selection. The renderer's `PointsHandler`
import may move to the public `sidus.tools.handlers` path in the handler-conversion
handoff; cosmetic.

## Comments

Grilling round 1 (2026-10-06) settled all four questions as recommended: exclude
annotation-only keys from the feature-type scan; converge dtype handling with no
normalization; keep renderer-side `dropna` as the only NaN handling and rule the
missing-color feature out of scope; accept recompute-per-pass on dask with no persist.
Facts grounding the round: elements carry no feature type (`grep` of `src`); the
dtype-parametrized renderer tests already cover int/string/categorical frame columns on
both backends; pandas 3.0.5 `str` and object are both `is_string_dtype`; a pandas merge
keeps categorical dtype under both policies and int only under `inner`.
