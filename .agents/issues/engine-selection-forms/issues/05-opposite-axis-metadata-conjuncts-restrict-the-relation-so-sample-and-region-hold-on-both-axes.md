# Opposite-axis metadata conjuncts restrict the relation, so sample and region hold on both axes

Type: build
Status: done
Blocked by: 01
Skills: sidus-dataflow-management, sidus-pytest-conventions, sidus-documentation, sidus-uv-commands

## What to build

An analyst running `query(sdata, "pt15", tables="merged", axis="var")` on a merged
multi-sample table sees sample `pt15`'s rows in the matrix, in the subset table, and in
any reduction over cells, and `query(..., axis="var", where={"sampleid": "pt15"})`
restricts the rows the plan reads rather than failing to resolve; a sample the table does
not carry, or a region it does not declare, restricts nothing under ADR 0001. The engine
prepares every selection the same way: it splits the plan's filter into its top-level
`and` conjuncts; a conjunct whose every column reads a column of the opposite axis's
metadata frame, named directly and not through an id column, is a relation restriction;
those conjuncts are compiled on the opposite axis, must produce a mask, and their mask
subsets the engine's table along that axis; the remaining plan is compiled against the
restricted relation, which keeps position-pinned reads valid, and the mask, data, and
table forms all run against it. A conjunct mixing an opposite-axis column with a
query-axis column, or naming a value of the opposite axis's index, is not a restriction
and compiles as today. `on_sampleid` drops its `var`-axis guard, so it and `on_region`
append their predicate on both axes; on the query axis the predicate stays in the plan's
filter and the mask stays full length. The compile-once entry points are not routed
through the restriction, and the engine's docstring says so. The conjunct-flattening
helper moves from the coordinator to the query traversal utilities, and the coordinator
calls it there; the coordinator's behavior is unchanged.

## Acceptance criteria

- [x] On a two-sample table with a `var`-axis engine, `on_sampleid` followed by
      `select_data`, `select_masks`, and `select_table` return the carried sample's rows of
      the matrix, a mask that is `var`-length when the plan also carries a `var` predicate
      and `None` when the restriction was the whole filter, and a copy whose `obs` holds
      that sample alone; an uncarried sample restricts nothing; pinned on the engine in a
      relation-restriction class.
- [x] The same holds for `on_region` on the two-region fixture with a `var`-axis engine.
- [x] A user predicate on `var` metadata in an `obs`-axis plan cuts the matrix's columns;
      a conjunct mixing an opposite-axis column with a query-axis column raises today's
      error; pinned on the engine.
- [x] `on_sampleid` appends its predicate on `var`; the former "`var` axis leaves the plan
      unchanged" pin is replaced; `on_region`'s pins pass unchanged.
- [x] On `obs` the sample and region masks stay full length and the coordinator's
      restriction reporting is unchanged; the coordinator and query wrapper tests pass
      unchanged.
- [x] The conjunct helper lives in the query traversal utilities with one pin that it
      flattens nested `and` and leaves `or` and `not` whole; the coordinator calls it.
- [x] The tables handler's sample-restriction test gains one `var`-axis case whose matrix
      for a carried sample holds that sample's rows.
- [x] The engine's class docstring describes the preparation step, that the compile-once
      entry points skip it, and that the restriction holds on both axes.
- [x] Targeted pytest on the engine, query utils, coordinator, query wrapper, and tables
      handler tests passes; ruff check and format pass on every touched file.

## Comments

- 2026-10-23: Landed. Every selection form of the AnnData engine first splits the plan's
  filter into its top-level `and` conjuncts; a conjunct whose every column is a column of
  the opposite axis's metadata frame, named directly, is compiled on the opposite axis
  into a mask that subsets the table along that axis, and the remaining plan runs on an
  engine over the restricted table (the table form builds that view with anndata's
  default category removal, so a sample's copy names that sample alone; the mask and data
  forms keep every category). `on_sampleid` appends its predicate on both axes. The
  compile-once entry points skip the restriction, as the engine docstring states. The
  conjunct helper moved to the query traversal utilities and the coordinator calls it
  there. On a `var`-axis plan whose only filter is the sample or region restriction the
  mask form returns `None`, since no filter remains on the query axis; the engine pin
  pairs the restriction with a `var` predicate to observe a `var`-length mask. Owning
  pins: `tests/tools/_query/backends/test__anndata.py::TestRelationRestriction`
  (`test_every_form_reads_the_kept_rows_when_a_var_axis_plan_is_restricted`,
  `test_a_var_metadata_conjunct_cuts_the_matrix_columns_when_the_plan_is_on_obs`,
  `test_the_conjunct_is_refused_when_it_mixes_both_axes`),
  `TestSampleRestriction::test_the_plan_is_restricted_to_the_sample_when_the_table_carries_it`
  (now on both axes),
  `tests/tools/_query/test__utils.py::TestExprTraversal::test_conjuncts_flattens_nested_and_when_or_and_not_stay_whole`,
  and
  `tests/tools/handlers/test__tables.py::TestTablesHandlerSampleRestriction::test_query_restricts_the_matrix_to_a_carried_sample_when_the_axis_is_var`.
