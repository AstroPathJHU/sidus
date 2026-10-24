# The subset table is an engine selection, and the sample restricts every table path

Type: build
Status: ready-for-agent
Blocked by: 01
Skills: sidus-dataflow-management, sidus-pytest-conventions, sidus-exceptions, sidus-documentation, sidus-uv-commands

## What to build

An analyst querying a merged multi-sample table for one sample gets that sample's rows
whether they ask for the values, the subset table, or the mask, and the three agree in
length and order; a sample the table does not carry restricts nothing (ADR 0001). The
AnnData engine owns the subset-table projection as a third selection beside its mask
and data selections: rows on the engine's axis kept by the filter, variables narrowed to
projected `var` fields, the observation frame narrowed to projected `obs` columns, an
axis nothing resolves on kept whole, the region, instance, and sampleid key columns and
`uns` always kept, and the mask-shape error raised for a ragged or two-axis filter. The
query wrapper runs a plan in three forms, masks, data, and table, each restricting to
the sample through the engine before running. The tables handler's `query` dispatches
its as-table branch through one private as-table method that folds an added projection
ahead of the attached plan's projections, and its filter-only values path reads the
primary matrix of the table form's result; the handler no longer builds a row mask or
reads compiled-expression fields itself.

## Acceptance criteria

- [x] The AnnData engine exposes the table selection with the contract above; the engine
      protocol is not extended, and the table-selection matrix (rows on `obs` and on
      `var`, var and obs narrowing, whole copy without filter or projection, keys and
      `uns` retained, ragged and two-axis raises) is pinned in the engine's test module,
      moved from the tables handler tests.
- [x] The query wrapper has a table form beside its mask and data forms, and the data
      form takes `sampleid`; all three apply the sample through the engine's loose-label
      rule.
- [x] `TablesHandler.query` keeps its signature (minus nothing yet; `as_mask` leaves in
      ticket 03), routes `as_table` through one private as-table method, and its
      filter-only values path uses the table form; the handler's row-mask helper is
      removed and the mask-shape error is raised from the engine.
- [x] On a merged multi-sample table built with the synthetic builders, the values, the
      subset table, and the mask for a requested sample are all restricted to that
      sample's rows, and all unrestricted for a sample the table does not carry; this is
      pinned on the tables handler as its delta, and `query`'s docstring documents the
      restriction.
- [x] The existing tables handler query tests other than the moved matrix keep passing
      unchanged.
- [x] Targeted pytest on the engine, query wrapper, tables handler, and query-API tests
      passes; ruff check and format pass on every touched file.

## Comments

- 2026-10-23: The filter-only decision here, the handler's values path reading the
  primary matrix of the table form's result, is superseded by ticket 02 of
  `engine-selection-forms`: the engine's data selection answers a filter-only plan with
  the matrix cut along the query axis, and the handler's `query` is a dispatch over the
  query wrapper's forms.
