# A flat filter restricts the relation before it projects, and the tables handler dispatches

Type: build
Status: done
Blocked by: 01
Skills: sidus-dataflow-management, sidus-pytest-conventions, sidus-documentation, sidus-uv-commands

## What to build

An analyst running `query(sdata, "pt15", tables="rna", where={"leiden": "0"})` gets the
primary matrix of the matching cells from the engine's data selection, and with
`axis="var"` the matrix cut to the matching features; `select(column=agg("score",
"mean"), where={"group": "A"})` is the mean of group A; a reduction of the matrix onto the
query axis under a filter summarizes the kept rows; a projected categorical keeps its
full category list under a filter; and a filter spanning both axes with nothing projected
returns the matrix as a masked array under ADR 0002. The compiler's select lowering
defaults the projection to the primary matrix whenever the plan projects nothing, and a
flat mask aligned to the query axis restricts the relation along that axis before the
projection reads, with anndata's unused-category removal switched off around that subset.
A ragged filter against the default matrix is refused at compile as a ragged filter on a
flat projection. `TablesHandler.query` becomes a dispatch: the query wrapper's table form
under `as_table`, its data form otherwise, with the filter-only detour and its comment
gone, and its docstring describes the matrix, masked-matrix, and error forms. A dated
comment on ticket 02 of the query-api-and-mask effort notes that its filter-only decision
is superseded here.

## Acceptance criteria

- [x] A filter-only plan returns the matrix cut along the query axis on `obs` and on `var`;
      pinned on the engine (the matrix parametrization moves here from the tables handler,
      which keeps one filter-only pin through `query`).
- [x] A scalar reduction of a flat column under a filter equals the reduction over the
      kept rows, and a reduction of the matrix onto the query axis under a filter does the
      same; pinned on the engine with hand-derived values from the fixture docstrings.
- [x] A projected categorical column under a filter keeps its categories; pinned on the
      engine.
- [x] A spanning filter with nothing projected returns a masked matrix; a ragged filter
      with nothing projected raises the ragged-filter compile error; pinned on the engine.
      The tables handler's raise-form pins for these two cases are removed (the table-form
      cases move in ticket 03).
- [x] `TablesHandler.query` holds no filter-only branch and reads no compiled artifact
      fields; its docstring states the forms and errors above and that the sample
      restricts every form.
- [x] Ticket 02 of `query-api-and-mask` carries a dated comment under `## Comments`
      pointing at this effort.
- [x] Targeted pytest on the engine, query wrapper, tables handler, and query-API tests
      passes; ruff check and format pass on every touched file.

## Comments

- 2026-10-23: Landed. The compiler's select lowering defaults the projection to the
  primary matrix whenever the plan projects nothing, and a flat mask restricts the
  relation along the query axis, with anndata's unused-category removal switched off,
  before the projection reads it; a spanning mask still masks a two-dimensional
  projection in place and a ragged mask selects within a ragged projection. A
  multi-column frame is now indexed over the kept rows, since it is built after the
  restriction and nothing labels its rows. `TablesHandler.query` dispatches to the query
  wrapper's table or data form. Owning pins live in
  `tests/tools/_query/backends/test__anndata.py::TestSelectEvaluation`:
  `test_the_matrix_is_cut_along_the_query_axis_when_only_a_filter_is_given`,
  `test_the_reduction_summarizes_the_kept_rows_when_filtered`,
  `test_the_projected_categorical_keeps_its_categories_when_filtered`, and
  `test_the_matrix_is_masked_by_a_spanning_filter_and_refused_by_a_ragged_one`; the
  handler keeps one filter-only pin in
  `tests/tools/handlers/test__tables.py::TestTablesHandlerQuery`.
