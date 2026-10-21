# Public query surface: `query()` executes the query DSL against SpatialData

Status: done

## Problem Statement

`sidus` has a complete query language: `column`, `where`, `groupby`, `how`, and `join`
clauses, written as raw grammar (strings, mappings, lists) or built with the DSL
factories, normalized into an immutable plan and executed per relation by the AnnData
and spatial-frame engines, with the coordinator joining an annotation relation onto a
spatial relation. There is no user-facing way to apply that language to data. The only
execution paths are the typed handlers and the `Query` wrapper, which are implementation
surfaces: a user who wants "the spots of cluster 0 with their labels" has to construct an
element handler, know which typed sub-handler owns the element, and call the right getter.
The first draft of the selecting-data tutorial made this visible: it had to teach
`get_element_handler`, the `Query` class, and pydantic model dumps to show what a query
does.

Two naming facts make the current layout awkward. `query` is already the name of a DSL
factory that only builds a `Query`, so it cannot also be the verb that runs one. And the
DSL lives inside the query subpackage, so a function that executes a plan through the
handlers cannot sit beside the factories without an import cycle.

## Solution

`sidus.tools.query(data, ...)` runs a query and returns the selected data. It accepts a
`SpatialData` or a bare element, the same element selectors the rest of the package uses
(`sampleid`, `images`, `labels`, `shapes`, `points`, `tables`, `element_type`), the query
clauses as raw grammar or as DSL nodes, and the shared spatial context (`coordinate_system`,
`bbox`, `scale`). One resolved element returns its result directly: the annotated frame
for shapes, the lazy annotated frame for points, the projected values or the boolean
mask for a table, the selected raster for images and labels. Several resolved elements
return a `SpatialData` holding each element's result; `as_sdata=True` requests that form
explicitly and a warning is raised when several resolve without it.

The DSL factories move to `sidus.tools.query_dsl`, the `query` factory is replaced by the
executing function, and the query subpackage becomes private. `from sidus.tools import
query` plus `from sidus.tools.query_dsl import col, where, ...` is the whole user-facing
surface. The typed handlers' selection getters are renamed to one `query(element_id)`
method each, with the tables handler's mask method folded in as `as_mask`. The element
handler gains one `query` method that owns the per-element dispatch, and the tables
handler's `query` gains an `as_table` option so a queried table can be returned as a
subset table for the `SpatialData` form.

The selecting-data tutorial is rewritten on this surface so it teaches the query language
itself, every DSL factory used at least once, with no handler, `Query`, or model-dump
code.

## User Stories

1. As an analyst, I want to call `query(sdata, "pt15", tables="rna", column="leiden")`
   and get the cluster labels, so that reading a table field does not require a handler.
2. As an analyst, I want `query(sdata, "pt15", tables="rna", where={"leiden": "0"},
   as_mask=True)` to return the boolean mask of matching rows, so that a filter tells me
   which rows match without my projecting anything.
3. As an analyst, I want `query(sdata, "pt15", shapes="spots", column="leiden")` to
   return the spots frame annotated with the label, so that the implicit join between the
   element and its table is done for me.
4. As an analyst, I want `where`, `how`, and an explicit `join` to behave on the shapes
   exactly as they do through the handlers today, so that the public function adds no new
   semantics to the annotated frame.
5. As an analyst, I want `query(sdata["pt15_rna"], where=...)` and
   `query(sdata["pt15_spots"], where=...)` to work on a bare table or frame, so that I can
   query an element I already hold without wrapping it in a `SpatialData`.
6. As an analyst, I want `axis="var"` to align a table query to the genes, so that var
   columns can be read and filtered.
7. As an analyst, I want a plan built with `select(...)` to run through `query=` on a
   table and on a shapes element, so that one plan is reusable across elements.
8. As an analyst, I want naming one element kind (`tables="rna"`) to query only that
   kind, so that the sample's other elements are not pulled into the result.
9. As an analyst, I want `element_type="tables"` to restrict the query to a kind without
   naming the element, so that a sample-wide query on tables needs no element name.
10. As an analyst, I want `query(sdata, "pt15", where={"leiden": "0"}, as_sdata=True)` to
    return a `SpatialData` whose spots are filtered and annotated and whose table is subset
    to the same rows, so that a filtered sample can be passed on as one object.
11. As an analyst, I want a warning when several elements resolve and I did not ask for
    a `SpatialData`, so that a dict-shaped expectation fails loudly rather than silently.
12. As an analyst, I want a table inside a returned `SpatialData` to keep its region,
    instance, and sampleid keys and its sidus attributes, so that the subset is still a
    valid annotation table downstream.
13. As an analyst, I want a table inside a returned `SpatialData` to be narrowed to the
    projected genes or the projected observation columns, so that the projection means
    the same thing for a table as it does for a frame's labels.
14. As a developer, I want `ElementHandler.query(element_id)` to return one element's
    result and `ElementHandler.query()` to return every resolved element's result keyed
    by element id, so that the public function and other callers share one dispatch.
15. As a developer, I want `ElementHandler.query(as_sdata=True)` to assemble the
    `SpatialData`, with shapes transforms and points attrs preserved, so that the
    conversion lives with the handler that resolved the elements.
16. As a developer, I want `TablesHandler.query(as_table=True)` to return the subset
    table, so that table subsetting stays on the method that already owns table queries.
17. As a developer, I want the DSL factories importable from `sidus.tools.query_dsl` and
    the query internals private under `sidus.tools._query`, so that `sidus.tools.query`
    is unambiguously the function.
18. As a reader of the docs, I want the selecting-data tutorial to use `query()` and the
    DSL only, with each factory demonstrated once, so that it reads as a guide to the
    query language rather than to the package internals.
19. As a maintainer, I want the existing DSL and query tests to keep passing after the
    move, so that the rename is verified as behavior-preserving.

## Implementation Decisions

- The subpackage `sidus.tools.query` is renamed `sidus.tools._query` and keeps the IR,
  the `Query` wrapper, the parser, the compiler, the engines, and the coordinator. No
  compatibility shim is added: the name is reused by the function, so a module alias
  cannot coexist. The DSL module moves out to `sidus.tools.query_dsl`, which imports the
  private package and the element handler; nothing in the private package imports the
  DSL, so there is no cycle. Docstring cross-references to the old DSL location are
  updated.
- `query()` in `sidus.tools.query_dsl` replaces the former factory and is exported from
  `sidus.tools`. Its parameters are `data`, `sampleid`, then keyword-only `images`,
  `labels`, `shapes`, `points`, `tables`, `element_type`, `column`, `where`, `groupby`,
  `how`, `join`, `query`, `coordinate_system`, `bbox`, `scale`, `axis` (default obs),
  `as_mask` (default false), `as_sdata` (default false), and further keyword arguments
  passed through as element properties. `strict` and `allow_extras` are not exposed.
  `axis`, `as_mask`, and `as_sdata` are consumed by the function and never reach element
  resolution, which rejects unknown keys. `as_mask=True` returns the filter's boolean
  mask for a table instead of the projected values; without it a filter with no
  projection returns the primary matrix restricted by the filter. Combining `as_mask`
  with `as_sdata` raises a `QueryReturnFormError` (a `SidusValueError`).
- `query=` accepts a built plan or query, the same way the mapping grammar's `query` key
  does; the parameter keeps that name for consistency.
- When `element_type` is not given and at least one element keyword is, resolution is
  restricted to the element kinds named. Without that restriction a sampleid pulls every
  element of the sample into context, which would turn a single-table query into a
  multi-element result.
- Return shape: with one resolved element the function returns that element's result;
  with several it returns a `SpatialData`, warning first when `as_sdata` was not set.
  `as_sdata=True` returns a `SpatialData` for one element too. Each element is executed
  once.
- `ElementHandler.query(element_id=None, *, axis="obs", as_mask=False, as_sdata=False)`
  is the one new element-handler method. Per kind: images and labels return the image
  handler's transformed element (channels, scale, bbox, coordinate system applied;
  identity transforms return the element or a slice); shapes return the annotated frame;
  points return the lazy annotated frame; tables return `query` on that table for the
  given axis, with `as_mask` passed through and `as_table` set when a `SpatialData` is
  being assembled. Dispatch calls each typed handler's `query(element_id)` through the
  existing per-type handler lookup; no new per-type classes.
- The typed handlers' getters `get_shape`, `get_shapes`, `get_points_table`,
  `get_points_tables`, `get_data`, and `get_image` are renamed to one `query` method per
  handler whose first parameter is `element_id`: without it a dict keyed by element id
  over the handler's resolved elements, with it that element's result alone. Shapes and
  points keep their smallest-first dict order; the tables method keeps `sampleid` and a
  bare `AnnData` input. `masks_from_query` folds into the tables method as `as_mask`.
  The old names are removed without aliases, and the annotated-frame method on the
  shapes and points base becomes private, called only by their `query` methods.
- In the `SpatialData` form, a points frame has its source element's attrs re-attached
  after annotation, because dask expressions drop them; shapes already keep their
  transforms through annotation, and get their instance index back, since the annotated
  frame moves a named index into a column and a table annotates shapes by their index.
  A table whose annotated shapes or points are also in the result is restricted to the
  rows of the instances that survive in them (bbox, sample, and region limits); a table
  returned alone keeps its filter-only subset.
- `TablesHandler.query` gains keyword-only `as_table=False`. `True` returns a copy of
  the table subset to the rows the filter keeps on the queried axis (the whole table when
  there is no filter), with `var` narrowed to projected var-axis fields and the `obs`
  frame narrowed to projected observation columns. The region key, instance key, and
  sampleid key columns and the `uns` attributes are always kept. Projected fields are
  read from the plan's columns and their axis from the compiled expression; name lookup
  is not re-implemented.
- The multi-element warning uses the package warning transport (a `WARN` constant and
  `sidus_warning`), following the exceptions conventions.
- Shared docstring substitutions for `column` and `where` are broadened from "table
  annotation" wording to the query grammar, and `groupby`, `how`, `join`, and `query`
  entries are added, so the function, the resolver, the plot classes, and the table
  analyzers document the clauses with one text.
- `AGENTS.md`'s query bullet is updated to the new layout. No new ADR; ADRs 0003 and
  0007 to 0010 stand as written and are not edited.
- The tutorial is regenerated from a cell builder and executed from its own directory so
  the stored outputs are what the docs render. It keeps its label, the shipped Visium
  samples under the repository's test data, and the landing-card image. Its imports are
  `query` from `sidus.tools` and the factories from `sidus.tools.query_dsl`; it
  demonstrates `col`, `where`, `and_`, `or_`, `not_`, `logical`, `alias`, `agg`, `join`,
  `select`, and `query` at least once each, covers table projection and filtering, the
  var axis, shapes annotation with `how` and an explicit join, reusable plans, bare
  elements, the multi-element `SpatialData` form, and closes with the same selectors on a
  spatial plot. The landing page card names the function and the DSL module.

## Testing Decisions

Behavior is tested at four seams, exhaustive cases at the owning layer and higher entry
points pinned only for their delta:

- `sidus.tools.query()`: single-result unwrapping per element kind, the boolean mask with
  `as_mask=True` and the filtered matrix without it for a filter-only table query,
  `axis="var"`, bare table and frame inputs, `query=` with a
  built plan equal to the keyword clauses, restriction to the named element kinds and to
  `element_type`, the warning and `SpatialData` return for several elements, and
  `as_sdata=True` for one and several. The warning is asserted with `pytest.warns`,
  since warnings are errors under pytest.
- `ElementHandler.query`: one entry per resolved element in element order with the
  per-kind result, a single element's result when `element_id` is given, and the
  `SpatialData` form keeping shapes transforms and points attrs and holding the subset
  tables. Points laziness is asserted with the `refuse_compute` scheduler helper.
- `TablesHandler.query(as_table=True)`: rows subset by the filter on the queried axis,
  var and obs narrowing by the projection, key columns and attributes retained, the whole
  table when there is no filter, `as_table=False` unchanged, and the raise when combined
  with `as_mask`.
- The typed handlers' `query`: the no-id dict and the single-id result per handler,
  equal to what the removed getters returned, and `as_mask` on the tables handler.
- `sidus.tools.query_dsl` factories: the existing DSL tests moved to the new module path
  without changes in what they assert.

Inputs come from the synthetic builders (`create_sdata` with `SpatialDataConfig`, the
shared `sdata`, `adata`, shape, and points fixtures). Prior art: the annotated-frame
tests on the shapes handler, the tables handler query tests, and the DSL construction
tests. The moved private-package tests keep passing as the behavior-preservation check
for the rename.

## Out of Scope

- Changing what the engines or the coordinator compute; the annotated frame, the grain
  rule, and the join contract are unchanged.
- A separate masks function; the mask is the `as_mask=True` form of a table query.
- Cross-sample element selection as a documented workflow; a later tutorial on element
  selection covers the selectors as uniform package input.
- Other gaps in the `sidus.tools` exports (for example the points handler).
- Running the Sphinx build.

## Further Notes

- The notebook's first execution in this session showed that the tables handler's
  `get_data` takes a field name plus column fields as keywords, not the mapping grammar;
  the public function accepts the grammar because it goes through element resolution.
- A plot of the filtered spots colors only the selected clusters but the legend still
  lists every category of the categorical dtype; that is plotting behavior and is left
  alone.
