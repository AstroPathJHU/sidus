# Selection restricts the relation before it projects: the AnnData engine owns every selection form

Status: done

## Problem Statement

An analyst querying a table hits four seams where the result depends on which door they
came through rather than on the plan they wrote.

A plan with a filter and no projection does not return data from the engine's data
selection; it returns the mask. The tables handler papers over this by detecting the
filter-only case, running the table form, and reading the primary matrix of the copy.
The handler has to know which plans the engine answers with data and which with a mask,
and no other caller of the engine gets the detour.

A reduction projected under a filter reduces the whole column and then tries to index
the scalar by the mask, so `mean` of a score "where group is A" is an error rather than
the mean of group A. The spatial frame engine filters its relation before projecting; the
AnnData engine filters after, which is why the scalar case breaks and why a two-dimensional
read filtered on the `var` axis would be indexed along the wrong axis.

The table form of a plan is narrowed to the fields the plan reads by walking every column
under each projection and compiling each one a second time, only to read where it
resolved. The compiled projections already carry that, but the rule that reads it is keyed
on the artifact's alignment axis, which a reduction rewrites, so the narrowing does not
hold under an aggregation. Across the mask, data, and table forms the same plan's clauses
are compiled up to three times.

The sample restriction stands down on the `var` axis and the region restriction does not,
yet both read an `obs` column, so the region restriction on a `var`-axis plan would fail to
resolve. On a merged multi-sample table, a `var`-axis query cannot be restricted to a
sample at all: the matrix, the subset table, and any reduction over cells see every
sample's rows.

The table form refuses a filter spanning both axes and a ragged filter with the mask-shape
error, even though the mask form returns those masks and ADR 0002 already says how a
two-dimensional mask applies to a matrix.

## Solution

Every selection form runs the same way: the relation is restricted first, then the plan
reads it. A plan's flat filter restricts the relation along the query axis before the
projection reads, so a projected reduction summarizes the kept rows, a two-dimensional
read is cut along the right axis, and a plan with nothing projected returns the primary
matrix of the kept rows on either axis. A conjunct of the filter that reads metadata of
the opposite axis, which is what the sample and region restrictions are on a `var`-axis
plan, restricts the relation along that axis before anything else runs, on either axis,
and the sample and region restrictions append their predicate on both axes with no
per-axis guard. A projected categorical keeps its categories under a filter, as it does
today.

The engine compiles a plan's clauses once per selection and narrows the table form from
the compiled projections themselves, by the store and position a projection reads, which
survive aliasing and reduction. The table form applies a mask in the shape it was read
in: a flat mask subsets the rows, a mask spanning both axes masks the table's matrices,
and a ragged mask keeps in the ragged store only the elements it keeps. The mask form
returns the filter's mask in whatever shape it has, regardless of what the plan projects.
The tables handler's `query` becomes a dispatch over the query wrapper's table and data
forms with nothing of its own.

A mask read from a dense multi-column `obsm` or `varm` store, a wide mask holding one
boolean per element of that store, selects the way a ragged mask does: it filters a
projection of that store, and in the table form it filters that store in the copy, when
the plan projects the store. With nothing projected it is refused on the data form, and
the table form without a projection of the store raises the mask-shape error, since
neither the matrix nor the rows have a shape for it.

## User Stories

1. As an analyst, I want `query(sdata, "pt15", tables="rna", where={"leiden": "0"})`
   to return the primary matrix of the matching cells from the engine's data selection,
   so that a filter-only plan is data wherever it runs, not just through the handler.
2. As an analyst, I want the same plan with `axis="var"` to return the matrix cut to the
   matching features, so that the axis I ask for is the axis the matrix is restricted on.
3. As an analyst, I want `select(column=agg("score", "mean"), where={"group": "A"})` to
   return the mean of group A, so that a reduction under a filter summarizes the rows the
   filter keeps.
4. As an analyst, I want `agg(col(layer_name="counts"), "mean")` under a filter on `obs`
   to average the kept cells only, so that a per-feature summary respects the filter.
5. As an analyst, I want a projected categorical column to keep its full category list
   under a filter, so that colors and category orders stay stable across subsets.
6. As an analyst, I want a filter spanning both axes with nothing projected to return the
   matrix as a masked array, so that ADR 0002's masked-array contract holds whether or
   not I named the matrix.
7. As an analyst, I want a ragged projection filtered by a ragged predicate to return the
   filtered ragged values, so that per-element selection works where the data is ragged.
8. As an analyst, I want `query_mask` to return a ragged or two-dimensional mask without
   an error whatever the plan projects, so that reading the mask never depends on the
   projection I am not applying.
9. As an analyst, I want `query(..., as_table=True)` with a filter spanning both axes to
   return the table with its matrices masked, so that the table form agrees with the
   masked matrix the data form returns.
10. As an analyst, I want `as_table=True` with a ragged predicate to return the table
    whose ragged store holds only the elements the predicate keeps, so that the subset
    table carries the selected records and every row.
11. As an analyst, I want `select(column="X_pca", where=where("X_pca", 0, ">"))` to
    return the embedding with the failing elements masked, so that a predicate over a
    wide store selects within that store the way a ragged predicate does.
12. As an analyst, I want the same predicate with nothing projected, or in the table form
    without the store projected, to raise rather than guess which rows it means, so that
    a wide mask never silently collapses onto rows.
13. As an analyst, I want `query(sdata, "pt15", tables="merged", axis="var")` on a merged
    multi-sample table to see sample `pt15`'s rows in the matrix, the subset table, and
    any reduction over cells, so that the sample restriction holds on either axis.
14. As an analyst, I want a table queried with a sample it does not carry to be
    unrestricted on the `var` axis too, so that the loose-label rule of ADR 0001 holds
    on both axes.
15. As an analyst, I want `query(..., axis="var", where={"sampleid": "pt15"})` to
    restrict the rows the plan reads rather than fail to resolve, so that a predicate on
    the other axis's metadata means what it says.
16. As an analyst, I want `select(column=agg("var2", "mean"))` in the table form to narrow
    the variables to `var2`, so that narrowing follows the field a projection reads
    through an aggregation or an alias.
17. As a developer, I want the engine's region restriction to behave like its sample
    restriction on every axis, so that the two restrictions are one rule.
18. As a developer, I want the engine to compile a plan's clauses once per selection and
    share that between the mask, data, and table forms, so that the three forms cannot
    drift and nothing is compiled twice.
19. As a developer, I want the tables handler's `query` to be a dispatch over the query
    wrapper's forms, so that the handler holds no knowledge of which plans the engine
    answers with data.
20. As a developer, I want the coordinator's join path unchanged, so that the grain rule
    and the sample and region restrictions it reports keep their meaning.
21. As a maintainer, I want the execution order recorded as an ADR, so that the next
    reader knows restriction precedes projection on purpose.
22. As an analyst, I want a filtered projection of one column of a 100M-cell table to
    cost that column's kept rows, not every column of the metadata frame, so that a
    filtered read stays affordable however wide the table's annotations grow.

## Implementation Decisions

### Execution order on the AnnData engine

- The compiler's select lowering defaults the projection to the primary matrix whenever
  the plan projects nothing, with or without a filter. The filter-only case joins the
  existing no-clause case.
- A flat mask aligned to the query axis restricts the relation along that axis before the
  projection reads. The restriction is applied at the read: the mask is evaluated once
  against the table, and the projection runs against the table paired with the kept
  positions, which only the leaf reads consume. A metadata column is indexed by its rows,
  a layer by rows on `obs` or columns on `var`, a position-pinned feature by rows at its
  pinned position, and a ragged field by its rows, so a filtered selection costs what the
  plan reads and not the width of the metadata frames. The filter's own reads see the
  full table. Position-pinned reads stay valid because they pin the other axis, and an
  indexed categorical keeps its categories as it does today. A multi-column frame under
  a filter is indexed by the kept rows' positions in the source table. An anndata view
  of the relation is built only where a table is needed: the table form's copy and the
  opposite-axis relation restriction.
- A mask spanning both axes keeps ADR 0002: a two-dimensional projection comes back as a
  masked array; an axis-aligned or ragged projection is refused at compile.
- A ragged mask applies element-wise to a ragged projection, keeping missing elements
  missing (ADR 0004); against a flat projection, including the default matrix, it is
  refused at compile as today.
- A column resolved to a dense `obsm` or `varm` store without a ragged key is a wide read,
  known at compile from where it resolves; a mask built from one is a wide mask. A wide
  mask applies to a wide projection of the same store as a shape-preserving masked array,
  extending ADR 0002's rule from the matrix to the store the mask was read from. Applied
  to anything else, a flat column, the matrix, the default matrix when nothing is
  projected, or a wide projection of another store, it is refused at compile with a new
  compile-error case naming the projection and the store, in the style of the existing
  ragged-filter and spanning-filter cases.
- The mask-shape error is raised at execution by the table form only, for a wide mask when
  the plan projects no wide read of that store. The data form raises compile errors; the
  mask form never raises either.
- Known and in scope: the scalar reduction under a filter is fixed by this order; the
  spatial frame engine already runs this way and is untouched.

### Relation restriction by opposite-axis metadata

- The engine prepares every selection the same way: it splits the plan's filter into its
  top-level `and` conjuncts; a conjunct whose every column reads a column of the
  opposite axis's metadata frame, named directly and not through an id column, is a
  relation restriction; the rest remain the plan's filter. The restriction conjuncts are
  compiled on the opposite axis, must produce a mask, and their mask subsets the engine's
  table along that axis. The remaining plan is compiled against the restricted relation,
  which is what keeps position-pinned reads valid, and all three forms run against it.
- A conjunct mixing an opposite-axis column with a query-axis column, or naming a value
  of the opposite axis's index, is not a restriction; it compiles as today and reports
  today's error.
- The sample and region restrictions append their predicate on both axes. On the query
  axis the predicate is part of the plan's filter and the mask stays full length; on the
  other axis it is a relation restriction. The loose-label rule stands: a sample the
  table does not carry, or a region it does not declare, restricts nothing.
- The compile-once entry points (`compile`, `execute`) are not routed through the
  restriction; a restriction depends on the data. This is documented on the engine.
- The coordinator's table engine is `obs`-axis, so its sample and region stay query-axis
  conjuncts and its restriction reporting is unchanged. The conjunct-flattening helper
  moves from the coordinator to the query traversal utilities and the coordinator calls
  it there.

### One compile per selection, narrowing from the compiled projections

- The compiler gains one operation that compiles a plan's projections and filter together
  and validates them for a given use: applied to the projection (data form) or standing
  alone (mask and table forms). The mask form validates only that the filter is a mask.
  The engine's three selections call it; nothing else compiles a plan's clauses.
- The table form narrows from the compiled projection artifacts: a projection that pins a
  position on `var` keeps that variable; a projection that reads an `obs` column keeps
  that column; a projection that reads an axis index by name, a logical combination, or
  a whole matrix narrows nothing. The store and position a projection reads survive
  aliasing and reduction, so an aggregation narrows by the field it reduces. A projected
  pairwise comparison narrows by the column it compares, not the one it compares against.
  The region, instance, and sampleid key columns and `uns` are always kept.

### The table form applies a mask in the shape it was read in

- Flat on the query axis: the rows are subset, as today; the copy drops unused categories
  as anndata does, which is what lets a sample's subset table report that sample alone.
- Spanning both axes: every row is kept; the primary matrix and every layer of the copy
  carry the mask as shape-preserving masked arrays, applied after the copy is made since
  a view drops a mask. The data form masks the primary matrix for the same plan, so the
  two forms agree.
- Ragged: every row is kept; the ragged store the filter reads keeps only the elements the
  filter keeps, with a missing element treated as not kept. The table form is a
  materialized subset, the boundary at which ADR 0004's missing values become a decision,
  as a reduction is. Other stores are unchanged.
- Wide: every row is kept; when the plan projects a wide read of the store the mask was
  read from, that store in the copy carries the mask as a shape-preserving masked array,
  applied after the copy; other stores are unchanged. Without such a projection the table
  form raises the mask-shape error.

### The tables handler

- `query` resolves the table and attached plan, then returns the query wrapper's table form
  under `as_table` and its data form otherwise. The filter-only branch and the compiled
  row-mask reading are gone. Its docstring states: with nothing projected the primary
  matrix of the kept rows, or the masked matrix for a filter spanning both axes; the sample
  restricts on either axis; the mask-shape error for a mask with more than one boolean per
  row; the compile error for a ragged filter on the matrix.

### Documentation

- The engine's class and table-selection docstrings describe the preparation step, the
  execution order, and the narrowing rule. The query wrapper's form docstrings already read
  correctly.
- One ADR is recorded: selection restricts the relation before it projects, covering the
  flat filter on the query axis, the opposite-axis metadata conjunct, and the table form's
  shape-faithful application of spanning and ragged masks, with the date and the reason
  (reductions must summarize the kept rows; position-pinned reads must compile against the
  relation they run on).
- Ticket 02 of the query-api-and-mask effort gets a short dated comment noting that its
  filter-only decision was superseded here.

## Testing Decisions

Behavior is tested at three seams, exhaustive at the owning layer and higher entry points
pinned only for their delta. Inputs come from the engine's shared table fixtures, the
ragged table fixture, and the synthetic builders for a merged two-sample table; expected
values are derived by hand from the fixture docstrings.

- **AnnData engine** (prior art: the engine's data, table-selection, sample-restriction,
  region-restriction, and spanning-filter test classes), the owning seam:
  - A filter-only plan returns the matrix cut along the query axis, on `obs` and on `var`
    (the matrix pin moves here from the tables handler).
  - A flat filter restricts the relation before projection: a scalar reduction of a flat
    column equals the reduction over the kept rows; a reduction of the matrix onto the
    query axis likewise; a projected categorical keeps its categories.
  - The restriction is applied at the read: a dask layer projected under a flat filter
    stays lazy (the compute spy of the mocking guide sees no call) and a backed matrix
    under a flat filter returns the kept rows only; a multi-column frame under a filter is
    indexed by the kept rows' positions in the source table.
  - A filter spanning both axes with nothing projected returns a masked matrix; a ragged
    filter with nothing projected raises the ragged-filter compile error.
  - A wide predicate over a dense `obsm` store: with that store projected the data form
    returns it as a masked array with the failing elements masked; with nothing
    projected, a flat projection, or another store projected it raises the new compile
    error; the table form with the store projected masks that store in the copy with
    every row kept, and without it raises the mask-shape error.
  - A ragged projection under a ragged filter returns the filtered values with missing
    kept (existing pin, kept).
  - The mask form returns a ragged mask and a two-dimensional mask when the plan also
    projects a flat column.
  - Table selection: narrowing through an aggregation and an alias; an index-named read
    narrows nothing; the existing matrix of rows, var and obs narrowing, whole copy, and
    key retention; a spanning filter masks the copy's matrix and layers with every row
    kept; a ragged filter keeps every row and only the kept elements of the ragged store.
  - Sample restriction: the predicate is appended on `var` too (the `var`-axis
    "unchanged" case goes). A new relation-restriction class: on a two-sample table with a
    `var`-axis engine, the data, mask, and table forms under a carried sample see that
    sample's rows and a `var`-length mask, and an uncarried sample restricts nothing; the
    same for a region on the two-region fixture; a user predicate on `var` metadata in an
    `obs`-axis plan cuts the matrix's columns; a mixed conjunct raises today's error.
- **Tables handler** (prior art: the handler query and sample-restriction classes), delta
  only: one filter-only pin through `query`; the raise-form pins move to the engine; one
  `var`-axis case on the merged table whose matrix for a carried sample holds that
  sample's rows.
- **Query traversal utilities** (prior art: the walk tests): one pin that the conjunct
  helper flattens nested `and` and leaves `or` and `not` whole.
- No new pins on the query wrapper, the coordinator, or the public query functions.

## Out of Scope

- Filtering a ragged projection by a flat predicate on a different store, or a flat
  projection by a ragged predicate; the ragged-filter compile error stands.
- A wide mask applied across stores, or to a store of the other axis; a wide mask selects
  within the store it was read from only.
- Routing the compile-once entry points through the relation restriction.
- Any change to the spatial frame engine, the coordinator's join contract, or the grain
  rule.
- Writing a masked copy to disk; a masked matrix is an in-memory form and anndata writes
  its data buffer without the mask.
- Grouped reductions, and the selecting-data notebook.

## Further Notes

- The tables handler's detour read the kept rows' matrix through the table form, so its
  values are unchanged by this spec; what changes is that the engine now answers the
  same way for every caller, and the two error forms the handler raised become the
  engine's: a masked matrix for a spanning filter, the compile error for a ragged one.
- Restriction must precede compilation for opposite-axis conjuncts because indexed reads
  pin positions against the schema table at compile time; subsetting the relation after
  compiling would silently shift a `var`-axis plan's pinned `obs` positions.
- An anndata view copies the kept rows of every `obs` and `var` column when it is built,
  whatever the plan reads, and strips unused categories from them under a setting that
  defaults on. The data form therefore restricts at the read and never builds a view: an
  indexed categorical keeps its categories on its own. The table form builds the view
  because it needs a table to copy, and keeps anndata's default so a subset table's
  sampleid categories name the samples it holds, which the sidus key helpers read.
- A view of a masked matrix drops the mask, which is why the table form masks the copy
  rather than subsetting through a masked relation. The implementer verifies that an
  `obsm` store holds a masked array through `.copy()` the way the matrix and layers do.
- A wide mask applies as a masked array rather than by dropping elements because dropping
  would turn a dense store ragged, changing its type for every downstream reader, while
  the masked array keeps the store's shape and lets reductions skip masked values, which
  is the reasoning ADR 0002 already records for the matrix.

## Comments

- 2026-10-23: Ticketed as `issues/01`-`05`. No ADR is recorded for the execution order (decided at ticketing); the Documentation section's ADR item and the "execution order is recorded" story do not apply. Docstrings land with the ticket that changes the behavior they describe.
- 2026-10-23: Amended after ticket 02 landed. The data form's query-axis restriction is
  applied at the read rather than by an anndata view, because the view copies the kept
  rows of every `obs` and `var` column when it is built (measured at 122 MB against 5 MB
  for one column of a 2M-row, 31-column `obs` frame with a quarter of the rows kept).
  Ticket 02's view is the interim mechanism; ticket 06, blocked by 04 and 05, moves the
  restriction to the read and restores the multi-column frame's source-position index.
- 2026-10-23: Code review. An axis index projected by name beside other columns under a
  flat filter came back all NaN and now carries the kept positions as its index; an
  opposite-axis restriction that keeps every row now skips the anndata view. A partial
  opposite-axis restriction still materializes the kept rows of each store it reads through
  a view, a scale cost left for a follow-up decision.
