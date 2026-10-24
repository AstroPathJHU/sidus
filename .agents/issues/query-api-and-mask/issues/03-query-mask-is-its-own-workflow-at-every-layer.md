# `query_mask` is its own workflow at every layer

Type: build
Status: ready-for-agent
Blocked by: 02
Skills: sidus-dataflow-management, sidus-exceptions, sidus-documentation, sidus-pytest-conventions, sidus-uv-commands

## What to build

An analyst calls `query_mask(sdata, "pt15", tables="rna", where={"leiden": "0"})` and
gets the boolean mask of the matching rows; with `axis="var"` the mask aligns to the
features, and a built plan through `select=` merges with `where` the way `query` merges
them. The function resolves tables only, accepts further keywords as element properties,
returns a NumPy array, a pandas `Series`, an `ak.Array` for a ragged predicate, or
`None` without a filter, and raises `QueryMaskError` naming the resolved elements when
zero or several tables resolve. `ElementHandler.query_mask` returns the named table's
mask or a dict over the resolved tables, raising `QueryMaskError` for a non-table element
or no resolved table. `TablesHandler.query_mask` returns what the former `as_mask` branch
returned, with the same added-predicate keywords and dict form. `as_mask` is gone from
`query`, `ElementHandler.query`, and `TablesHandler.query`, so a filter-only table query
through `query` still returns the filtered matrix and no return-form combination needs
refusing: the return-form error class and both of its messages are removed. The
signatures touched here carry named result types: a result type for one element's query
result and a mask type live in the shared types, so `query` returns the result type or a
`SpatialData`, `query_mask` returns the mask type, and the handler methods use the same
names instead of `Any` or a repeated inline union.

## Acceptance criteria

- [x] `sidus.tools.query_mask` exists in the query-API module with the signature
      `(data, sampleid=None, *, tables=None, where=None, select=None, axis="obs",
      **kwargs)`, is exported from `sidus.tools`, and is pinned for one table, `axis="var"`,
      a built plan, and the raises for zero and several resolved tables.
- [x] `ElementHandler.query_mask(element_id=None, *, axis="obs")` and
      `TablesHandler.query_mask(element_id=None, sampleid=None, where=None, axis="obs",
      **kwargs)` exist with the contracts above and are pinned at their seams, including
      the dict forms and the non-table raise.
- [x] `as_mask` is removed from the three `query` methods and their docstrings; the
      shared "how each element kind is queried" substitution drops the mask wording.
- [x] The return-form error class is removed from the exceptions package and its
      exports; `QueryMaskError` keeps its one-table message and gains a message for a
      non-table element or no resolved table, following the exceptions conventions.
- [x] The former `as_mask` tests move to the new seams; the former return-form raise
      tests are deleted. The selecting-data notebook is not touched.
- [x] The shared types module defines a result type naming one element's query result
      (raster, tree, frame, lazy frame, array, series, data frame, ragged array, table,
      or none) and a mask type (array, series, ragged array, or none); `query`,
      `query_mask`, `ElementHandler.query`, `ElementHandler.query_mask`,
      `TablesHandler.query`, and `TablesHandler.query_mask` use them, and no `Any`
      return remains on those signatures.
- [x] Targeted pytest on the query-API, element handler, tables handler, and exceptions
      tests passes; ruff check and format pass on every touched file.
