# The table form narrows from the compiled projections and applies masks in their read shape

Type: build
Status: done
Blocked by: 01, 02
Skills: sidus-dataflow-management, sidus-pytest-conventions, sidus-exceptions, sidus-documentation, sidus-uv-commands

## What to build

An analyst asking for `as_table=True` gets a copy shaped by the mask the filter produced.
A flat mask subsets the rows on the query axis, as today, and the copy drops unused
categories as anndata does. A filter spanning both axes keeps every row and the copy's
primary matrix and every layer carry the mask as shape-preserving masked arrays, applied
after the copy is made, so the table form agrees with the masked matrix the data form
returns. A ragged filter keeps every row and the ragged store it reads keeps only the
elements it keeps, a missing element treated as not kept. The copy is narrowed from the
compiled projections themselves rather than by re-walking and recompiling columns: a
projection that pins a position on `var` keeps that variable, one that reads an `obs`
column keeps that column, and one that reads an axis index by name, a logical
combination, or a whole matrix narrows nothing, so `select(column=agg("var2", "mean"))`
narrows the variables to `var2` and an alias narrows by the field it reads. The region,
instance, and sampleid key columns and `uns` are always kept. The table form no longer
raises the mask-shape error for spanning or ragged masks.

## Acceptance criteria

- [x] `select_table` reads narrowing off the compiled projections returned by the
      clause-compiling operation; no column is compiled a second time.
- [x] Narrowing through an aggregation and through an alias keeps the field read; an
      index-named read narrows nothing; the existing rows, var and obs narrowing, whole
      copy, and key-and-`uns` retention pins pass; pinned on the engine.
- [x] A spanning filter in the table form keeps every row and masks the copy's matrix and
      every layer; the mask survives `.copy()`; pinned on the engine.
- [x] A ragged filter in the table form keeps every row and keeps only the kept elements of
      the ragged store, dropping missing ones; other stores are unchanged; pinned on the
      engine.
- [x] The engine's former mask-shape pins for spanning and ragged masks in the table form
      are replaced by the two behaviors above; the mask-shape error class and message stay
      for ticket 04.
- [x] The `select_table` docstring describes the narrowing rule and the three mask shapes.
- [x] Targeted pytest on the engine and tables handler tests passes; ruff check and format
      pass on every touched file.

## Comments

- 2026-10-23: Landed. `select_table` compiles the plan's clauses once through
  `compile_clauses` and narrows from the compiled projections by the store and position
  each reads (`_SelectEvaluator.narrowing`): a `var`-pinned position keeps that variable,
  an `obs` column keeps that column, through an alias or an aggregation, and an index
  read by name, a logical, or a whole matrix narrows nothing. A flat mask subsets the
  rows as before; a spanning mask keeps every row and masks the copy's `X` and every
  layer as dense masked arrays after the copy (`_SelectEvaluator.mask_matrices`); a
  ragged mask keeps every row and keeps only the kept elements of the ragged store it
  reads, missing ones dropped (`_SelectEvaluator.keep_ragged`). A logical now reports its
  first ragged operand's key, so a flat-and-ragged filter names the ragged store. The
  mask-shape error stays, raised only for an axis-aligned mask with more than one boolean
  per row (a multi-column `obsm` store), for ticket 04 to repurpose. Owning pins in
  `tests/tools/_query/backends/test__anndata.py::TestTableSelection`:
  `test_each_axis_narrows_to_its_projected_fields_and_keeps_the_keys_and_uns`
  (aggregated, aliased, and index-by-name cases added),
  `test_every_row_is_kept_and_the_matrices_masked_when_the_filter_spans_both_axes`,
  `test_every_row_is_kept_and_only_kept_elements_stay_when_the_filter_is_ragged`, and
  `test_the_selection_is_refused_when_an_aligned_mask_holds_several_booleans_per_row`.
- 2026-10-23: Code review. `_LogicalEvaluator.get_keys` reports the ragged operand's key,
  then the wide operand's, then the first flat key, so the table form finds the store a
  logical combination reads. Pinned at
  `tests/tools/_query/backends/test__anndata.py::TestRaggedSemantics::test_the_logical_reports_the_first_ragged_key_when_operands_are_ordered`.
