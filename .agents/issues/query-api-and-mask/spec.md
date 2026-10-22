# Query API and mask: the DSL returns to the private package, `query_mask` splits from `query`

Status: ready-for-agent

## Problem Statement

The public query surface landed last spec left three things in the wrong place and a
handful of behaviors that only partly hold.

The DSL factories (`col`, `where`, `select`, ...) live in a public module beside the
executing `query()` function only because that function imports the element handler, and
the handler imports the private query package. The factories themselves build nodes of
the private package's IR and belong with it; the public module exists for a cycle that
the factories do not cause.

`query()` carries a mask path through an `as_mask` flag. A mask is a different result
from a selection: it answers "which rows match" for one table and has no meaning for
shapes, points, or images, so the flag has to be refused in combination with `as_sdata`,
refused when several elements resolve, and documented on every layer as "tables only,
other kinds unaffected". The tables handler likewise has `as_mask` and `as_table` as two
flags on one method that cannot be combined. The mask is a workflow of its own and should
be named as one.

The table subset returned for the `SpatialData` form is computed on the tables handler by
reading the axis and index off the engine's compiled expressions. The handler is reaching
into the engine's artifacts to learn what the engine already knows, which is the sign that
the projection belongs on the engine.

Several behaviors around the query are asymmetric or compute when they need not:

- A points query without a bounding box computes the points extent before running, so
  points are only lazy when a box is given. The laziness tests pass a box to avoid it.
- On a merged multi-sample table, the mask path restricts rows to the requested sample
  while the values and table paths do not. This predates the public surface: the old
  values getter never passed the sample into its query either.
- In the `SpatialData` form a points frame with a named index does not get it back,
  because a dask `set_index` would compute; a shapes frame does.
- In the `SpatialData` form a table annotating a labels element is not restricted when
  the labels are cropped, while a table annotating shapes or points is.
- Restricting a table to the instances surviving in a points frame computes the whole
  points index.
- The public `query()` function's return type hint is `Any`.

## Solution

The DSL factories move back into the private query package and are re-exported from
`sidus.tools`, so `from sidus.tools import query, query_mask, col, where, select` is the
whole public surface; the `query_dsl` module is removed. The executing function stays
named `query` and moves to a public module named for what it is, the query API, which
also holds the new `query_mask` function.

`query_mask` returns the boolean mask of the rows one table's filter keeps. It resolves
tables only, takes the filter clauses, and raises when it does not resolve to exactly one
table. The mask workflow runs through a `query_mask` method on the element handler and on
the tables handler; `as_mask` is removed from `query`, from the element handler, and from
the tables handler, so no return-form combination needs refusing anywhere.

The subset-table projection moves onto the AnnData engine as a third selection beside
masks and data. The query wrapper gains the matching third execution form, and the tables
handler keeps a private as-table method that folds an added projection into the attached
plan and runs that form. The requested sample now restricts every path on the tables
handler alike, under the loose-label rule of ADR 0001.

The annotated frame clips only when a bounding box has been configured; an element's own
extent is never computed just to clip with it, so a points query is lazy with or without a
box. In the `SpatialData` form a points frame gets its named index back per partition, a
table annotating cropped labels is restricted to the ids left in the crop, an element
queried with no clauses and no box skips the restriction of its table entirely, and when
a points frame does restrict its table only the frame's key values are computed. `query`
and the handler methods carry a named result type instead of `Any`.

## User Stories

1. As an analyst, I want `from sidus.tools import query, col, where, select` to give me
   the executing function and the factories together, so that one import line is the
   whole query surface.
2. As an analyst, I want `query_mask(sdata, "pt15", tables="rna", where={"leiden": "0"})`
   to return the boolean mask of the matching rows, so that asking which rows match is a
   function of its own rather than a flag on `query`.
3. As an analyst, I want `query_mask` to raise naming the resolved elements when it does
   not resolve to exactly one table, so that a mask is never silently returned for the
   wrong table.
4. As an analyst, I want `query_mask` to accept `axis="var"` and a built plan through
   `select=`, so that the mask side of the language matches the selection side.
5. As an analyst, I want `query(..., where=...)` on a table with nothing projected to keep
   returning the filtered matrix, so that removing `as_mask` changes no selection result.
6. As an analyst, I want a points query without a bounding box to come back lazy, so
   that reading a large points element does not compute its extent first.
7. As an analyst, I want a points or shapes query without a bounding box to return the
   same rows it returns today, so that skipping the clip changes no selection.
8. As an analyst, I want `query(sdata, "pt15", tables="merged", column="leiden")` on a
   merged multi-sample table to return the rows of sample `pt15` only, so that the values,
   the subset table, and the mask of one sample agree in length and order.
9. As an analyst, I want a table queried with a sample it does not carry to return all
   its rows, so that the sample stays a loose label as ADR 0001 decides.
10. As an analyst, I want a points frame inside a returned `SpatialData` to keep its
    named index, so that it round-trips the way a shapes frame does.
11. As an analyst, I want a table annotating a labels element I cropped with a bounding
    box to hold only the rows of the ids left in the crop, so that the returned
    `SpatialData` is consistent across every element kind it holds.
12. As an analyst, I want `query(sdata, "pt15", as_sdata=True)` with no clauses and no
    box to leave the points lazy, so that assembling a sample as one object costs no
    compute it does not need.
13. As a developer, I want `TablesHandler.query_mask` to be the one route to a table's
    mask, with the added-predicate keywords the former `as_mask` branch accepted, so
    that the mask workflow is a method rather than a branch.
14. As a developer, I want `ElementHandler.query_mask` to dispatch to the resolved
    tables and refuse a named element that is not a table, so that the public function
    and other callers share one mask dispatch.
15. As a developer, I want the AnnData engine to own the subset-table projection, so
    that which axis a projected field narrows is decided where columns are compiled.
16. As a developer, I want the query wrapper to run a plan in three forms, masks, data,
    and table, each restricting to the sample the same way, so that the handler paths
    differ only in what they return.
17. As a developer, I want the tables handler's as-table path to be one private method,
    so that `query` reads as a dispatch over the forms.
18. As a developer, I want `query`, `query_mask`, and the handler methods to carry named
    result types, so that the union is written once and readers can find it.
19. As a maintainer, I want the DSL tests moved under the private package's test
    directory without changes to what they assert, so that the move is verified as
    behavior-preserving.

## Implementation Decisions

### Module layout

- The factories `col`, `alias`, `agg`, `where`, `logical`, `and_`, `or_`, `not_`, `join`,
  and `select` move to a private DSL module inside the private query package, keeping
  their signatures, docstrings, and doctests. The private package re-exports them beside
  the IR nodes, and `sidus.tools` re-exports them publicly. Nothing in the private package
  imports the handlers, so no cycle exists; the coordinator doctest imports the factories
  from the private package.
- The executing function keeps the name `query` and moves, with the new `query_mask`, to
  a public query-API module under `sidus.tools`; both are exported from `sidus.tools`.
  The `query_dsl` module is removed with no shim.
- Every import of `query_dsl` follows: the query, plotting, utils, and handler tests, the
  module docstrings in the IR, parser, and private package, the shared docstring
  substitutions, the tutorials landing card, and the query bullet of `AGENTS.md`.
  Cross-references point at the public re-export on `sidus.tools`. The selecting-data
  notebook is not touched; it is updated in a later task.

### The mask workflow

- `query_mask(data, sampleid=None, *, tables=None, where=None, select=None,
  axis="obs", **kwargs)` resolves tables only; the element kind is fixed, so no other
  element selector is a parameter. `where` is the filter as raw grammar or a built
  predicate; `select` is a built plan whose filter is masked, merging with `where` the
  way `query` merges them. Further keywords are element properties applied at
  resolution, such as `dtype`. It returns the one resolved table's mask: a NumPy array,
  a pandas `Series`, or an `ak.Array` for a ragged predicate, or `None` when there is no
  filter. It raises `QueryMaskError` naming the resolved elements when zero or several
  tables resolve.
- `ElementHandler.query_mask(element_id=None, *, axis="obs")` returns the named table's
  mask, or a dict keyed by table id over the resolved tables when no element is named.
  It raises `QueryMaskError` when the named element is not a table or, unnamed, when no
  table is resolved. The one-table requirement belongs to the public function, which is
  the layer that unwraps.
- `TablesHandler.query_mask(element_id=None, sampleid=None, where=None, axis="obs",
  **kwargs)` returns the mask the former `as_mask` branch returned, with the same
  added-predicate keywords (`where` names the field, with `value`, `operator`, an `agg`
  reduction, or column field inputs AND-joined onto the attached filter), and a dict over
  the handler's tables when no element is named.
- `as_mask` is removed from `query`, `ElementHandler.query`, and `TablesHandler.query`.
  `TablesHandler.query` keeps `as_table`. With no form left to combine, the return-form
  error class and both of its messages are removed; `QueryMaskError` keeps its
  one-table message and gains one for a non-table element or no resolved table. The
  mask-shape error stays and moves with the row-mask logic.

### The subset table on the engine

- The AnnData engine gains a table selection beside its mask and data selections. Given
  a plan it returns a copy of its table: rows on the engine's axis kept by the filter's
  mask, or all rows without a filter; the variables narrowed to the projected fields that
  resolve along `var` and the observation frame narrowed to the projected columns of
  `obs`; an axis nothing resolves on kept whole; the region, instance, and sampleid key
  columns and `uns` always kept. It raises the mask-shape error when the filter's mask is
  ragged or spans both axes. The engine protocol is not extended: the spatial frame
  engine's data selection already returns the whole filtered frame, which is its table.
- The query wrapper gains a third execution form for the table beside its mask and data
  forms, and its data form gains the `sampleid` the mask form already takes. All three
  restrict the plan to the sample through the engine's loose-label rule before running.
- `TablesHandler.query` keeps its signature minus `as_mask`. Its as-table branch becomes
  one private method that folds an added projection, when given, ahead of the attached
  plan's projections and runs the table form; its filter-only values path reads the
  primary matrix of the table form's result rather than masking by hand. The row-mask
  helper on the handler is removed, its behavior now the engine's.
- On a merged multi-sample table the values, the subset table, and the mask are all
  restricted to the requested sample when the table carries that sample and the plan
  does not already constrain the sample column, and are unrestricted otherwise. This is a
  behavior change for the values and table paths and is documented on `query`.

### Laziness and the `SpatialData` form

- The annotated frame clips to a bounding box only when one has been supplied at element
  or context scope. With none, the frame is read whole and its extent is not computed.
  A frame clipped to its own extent is the same selection, so no result changes; the
  bounds setters that plots use to resolve a spatial extent are untouched.
- In the `SpatialData` form a points frame whose source has a named index gets that index
  back per partition, which stays lazy and leaves the divisions unknown; a shapes frame
  keeps today's behavior.
- A table annotating a labels element held in the same result is restricted to the rows
  whose instance key is among the ids of the cropped raster, when the labels were cropped
  to a bounding box; the ids are read from the crop at the scale read, the finest scale
  of a multiscale result, and this reads the crop. Uncropped labels restrict nothing.
- An element queried with no clauses and no configured bounding box keeps every
  instance, so the table annotating it is not restricted and nothing is computed for it.
  When a points frame does restrict its table, only its binding key values are computed,
  not the whole frame or its index.

### Types and docs

- A named result type for one element's query result (raster, frame, lazy frame, array,
  series, frame, ragged array, table, or none) and a named mask type join the shared
  types. `query` returns the result type or a `SpatialData`; `query_mask` returns the
  mask type; the element-handler and tables-handler methods use the same names.
- The shared docstring substitution describing how each element kind is queried drops
  the mask wording; `query_mask` documents the mask. Public docstrings on the moved
  factories keep their doctests.
- The tutorials landing card names the function and the factories' public home.
- No new ADR. ADR 0001 governs the sample restriction; ADRs 0003 and 0007 to 0010 stand.

## Testing Decisions

Behavior is tested at six seams, exhaustive cases at the owning layer and higher entry
points pinned only for their delta. Inputs come from the synthetic builders (`create_sdata`
with `SpatialDataConfig`, including the points configuration with several partitions and a
merged multi-sample table) and the shared fixtures. Laziness is asserted with the
`refuse_compute` scheduler helper. Warnings are errors under pytest, so the multi-element
warning is asserted with `pytest.warns`.

- The AnnData engine's table selection (prior art: the engine's mask and data tests):
  rows kept by the filter on `obs` and on `var`, var narrowing by projected features and
  obs narrowing by projected columns, an axis with nothing projected kept whole, the
  whole copy without filter or projection, the key columns and `uns` retained, and the
  mask-shape error for a ragged and for a two-axis mask. The as-table matrix currently on
  the tables handler moves here.
- `TablesHandler.query` and `query_mask` (prior art: the tables handler query tests):
  the delta only. The mask through `query_mask` with and without the added predicate and
  the dict form; `query` with `as_table` folding an added projection; and, on a merged
  multi-sample table, the values, the subset table, and the mask all restricted to the
  requested sample and all unrestricted for a sample the table does not carry.
- The annotated frame (prior art: the shapes and points annotated-frame tests): the
  frame stays lazy without a bounding box, and the rows without a box equal the rows with
  the element's own extent as the box. The existing laziness tests drop their box.
- `ElementHandler.query` and `query_mask` (prior art: the element handler query tests):
  the mask dict over resolved tables and the raise for a non-table element; every
  element's result lazy without a box; the `SpatialData` form restoring a points named
  index lazily, restricting a table to the ids of cropped labels, skipping the
  restriction for an element with no clauses and no box so the points stay lazy, and
  restricting through points without computing more than the key column.
- `query` and `query_mask` (prior art: the public `query` tests): the delta only. The
  existing `query` tests continue minus the mask cases; `query_mask` returns the mask for
  one table, accepts `axis="var"` and a built plan, and raises for zero and for several
  resolved tables.
- The DSL factories: the existing factory tests move to the private package's test
  directory without changes to what they assert.

## Out of Scope

- A mask for a spatial relation: frames are filtered into an annotated frame, and the
  spatial frame engine's masks stay an internal seam.
- Strict sample filtering; an unmatched sample stays a no-op under ADR 0001.
- Restricting a table to uncropped labels, or to a cropped labels element outside the
  `SpatialData` form.
- Extending the engine protocol with the table selection.
- Changing what the coordinator computes, the grain rule, or the join contract.
- The selecting-data notebook: its imports and its `as_mask` cell go stale with this
  change and are updated, with a re-execution, in a separate task.
- Running the Sphinx build.

## Further Notes

- The context `bounds` a plot resolves as the union of element extents contains every
  element, so clipping to it excludes no rows; skipping the clip when only that union is
  set is safe. A user-supplied box lands as `bbox` at element or context scope and still
  clips.
- Reading the ids of a cropped labels raster is a compute over the crop, not the whole
  element, and only runs when a box cropped the labels; it is the price of a consistent
  `SpatialData`.
- The handler's as-table method is kept as asked even though it is thin once the engine
  owns the projection; it is the seam that folds an added projection into the attached
  plan.
