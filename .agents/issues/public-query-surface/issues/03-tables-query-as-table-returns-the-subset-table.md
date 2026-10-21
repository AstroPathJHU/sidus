# `TablesHandler.query(as_table=True)` returns the subset table

Type: build
Status: done
Blocked by: 02
Skills: sidus-dataflow-management, sidus-documentation, sidus-exceptions, sidus-pytest-conventions, sidus-uv-commands

## What to build

A caller holding a tables handler with a query attached asks `query(as_table=True)`
and receives a copy of the table as a valid annotation table instead of values or a
mask: the rows are those the query's filter keeps on the queried axis (every row when
the query has no filter), `var` is narrowed to the projected var-axis fields, and the
`obs` frame is narrowed to the projected observation columns. The region key, instance
key, and sampleid key columns and the `uns` attributes (spatialdata and sidus) are always
kept, so the subset still annotates its element and still carries its sidus keys.
`as_table=False`, the default, behaves exactly as today. Setting `as_table` and
`as_mask` together raises a `QueryReturnFormError` naming both flags, since each reshapes
the return.

This is the table half of the `SpatialData` form that `ElementHandler.query` (ticket 04)
assembles; it lands on the existing method rather than a new one.

## Acceptance criteria

- [ ] `TablesHandler.query` accepts a keyword-only `as_table` flag, default `False`, documented in
      its Google-style docstring beside the existing arguments.
- [ ] With a filter, the returned table holds only the rows the mask keeps on the given
      axis (`obs` by default, `var` when requested); without a filter it holds every row.
- [ ] Projected fields that resolve on the var axis narrow `var_names`; projected fields
      that resolve to `obs` columns narrow the `obs` frame; a projection names only
      which fields are kept and never adds or reorders rows.
- [ ] The region key, instance key, and sampleid key columns, and the `uns` attributes,
      are present on the subset even when the projection does not name them.
- [ ] Projected fields and their axis are read from the attached plan and the compiled
      expression; name lookup is not re-implemented in the handler.
- [ ] The subset is a copy; the table in the `SpatialData` is unchanged.
- [ ] `as_table=True` with `as_mask=True` raises a `QueryReturnFormError` through the
      package log-then-raise pattern, with the message held as a class constant and
      the test asserting on it.
- [ ] Tests at the tables-handler seam, on the synthetic `sdata` fixture, cover: rows
      subset on `obs`, rows subset on `var`, var narrowing, obs narrowing, keys and
      attributes retained, no filter returns the whole table, and `as_table=False`
      unchanged; they pass under `uv run pytest` on the narrowest node.
- [ ] `uv run ruff check` and `uv run ruff format --check` pass on the touched paths.
