# Opposite-axis metadata conjuncts restrict the relation, so sample and region hold on both axes

Type: build
Status: ready-for-agent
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

- [ ] On a two-sample table with a `var`-axis engine, `on_sampleid` followed by
      `select_data`, `select_masks`, and `select_table` return the carried sample's rows of
      the matrix, a `var`-length mask, and a copy whose `obs` holds that sample alone; an
      uncarried sample restricts nothing; pinned on the engine in a relation-restriction
      class.
- [ ] The same holds for `on_region` on the two-region fixture with a `var`-axis engine.
- [ ] A user predicate on `var` metadata in an `obs`-axis plan cuts the matrix's columns;
      a conjunct mixing an opposite-axis column with a query-axis column raises today's
      error; pinned on the engine.
- [ ] `on_sampleid` appends its predicate on `var`; the former "`var` axis leaves the plan
      unchanged" pin is replaced; `on_region`'s pins pass unchanged.
- [ ] On `obs` the sample and region masks stay full length and the coordinator's
      restriction reporting is unchanged; the coordinator and query wrapper tests pass
      unchanged.
- [ ] The conjunct helper lives in the query traversal utilities with one pin that it
      flattens nested `and` and leaves `or` and `not` whole; the coordinator calls it.
- [ ] The tables handler's sample-restriction test gains one `var`-axis case whose matrix
      for a carried sample holds that sample's rows.
- [ ] The engine's class docstring describes the preparation step, that the compile-once
      entry points skip it, and that the restriction holds on both axes.
- [ ] Targeted pytest on the engine, query utils, coordinator, query wrapper, and tables
      handler tests passes; ruff check and format pass on every touched file.
