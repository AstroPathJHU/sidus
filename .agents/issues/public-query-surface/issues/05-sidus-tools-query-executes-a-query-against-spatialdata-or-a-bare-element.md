# `sidus.tools.query()` executes a query against a `SpatialData` or a bare element

Type: build
Status: done
Blocked by: 04
Skills: sidus-dataflow-management, sidus-documentation, sidus-exceptions, sidus-pytest-conventions, sidus-uv-commands

## What to build

An analyst writes `from sidus.tools import query` and runs a query directly on data.
`query(sdata, "pt15", tables="rna", column="leiden")` returns the labels;
`query(sdata, "pt15", tables="rna", where={"leiden": "0"}, as_mask=True)` returns the
boolean mask, and without `as_mask` the same call returns the filtered primary matrix;
`query(sdata, "pt15", shapes="spots", column="leiden", how="left")` returns the
annotated frame; `query(adata, where=...)` and `query(gdf, where=...)` run on a bare
table or frame; `axis="var"` aligns a table query to the genes; `query=select(...)`
runs a built plan. Naming one or more element kinds queries only those kinds, and
`element_type` restricts without naming an element. When several elements resolve, the
function warns and returns a `SpatialData` holding each element's result; `as_sdata=True`
returns that form silently, for one element too.

The function replaces the former `query` factory in `sidus.tools.query_dsl` and is
exported from `sidus.tools`. Its parameters mirror element resolution and the spatial
plot without plumbing: `data`, `sampleid`, then keyword-only `images`, `labels`,
`shapes`, `points`, `tables`, `element_type`, `column`, `where`, `groupby`, `how`,
`join`, `query`, `coordinate_system`, `bbox`, `scale`, `axis`, `as_mask`, `as_sdata`, and
further
element properties as keywords. `strict` and `allow_extras` are not exposed. It builds
the element handler and calls `ElementHandler.query` (ticket 04), executing each element
once.

## Acceptance criteria

- [ ] `sidus.tools.query` is the executing function, exported in `sidus.tools.__all__`;
      the `query` factory no longer exists in `query_dsl`, and `select` remains the way
      to build a reusable plan.
- [ ] `axis`, `as_mask`, and `as_sdata` are consumed by the function and never reach element
      resolution; `query=` accepts a built plan or query, with the same result as the
      equivalent keyword clauses.
- [ ] When `element_type` is not given and at least one element keyword is, resolution
      is restricted to the kinds named, so a sampleid plus `tables="rna"` queries the
      table alone.
- [ ] One resolved element returns its result directly; several return a `SpatialData`,
      preceded by a warning through the package warning transport (a `WARN` constant and
      `sidus_warning`) when `as_sdata` was not set; `as_sdata=True` returns a
      `SpatialData` without a warning, for one or several elements; `as_sdata=True` with
      `as_mask=True` raises the handler's `QueryReturnFormError`.
- [ ] The docstring uses the shared substitutions; the `column` and `where` substitution
      texts are broadened from table-annotation wording to the query grammar, and
      `groupby`, `how`, `join`, and `query` entries are added, so the resolver, the
      spatial plot, and the table analyzers document the clauses with one text.
- [ ] The module docstring of `query_dsl` describes the factories as building nodes,
      `select` as building a reusable plan, and `query` as executing one, and references
      the either-or rule for raw grammar and built nodes.
- [ ] Tests at the function seam, on the synthetic fixtures, cover: each element kind's
      single result, the mask with `as_mask=True` and the filtered matrix without it for a
      filter-only table query, `axis="var"`, bare table and
      frame inputs, `query=` equal to keyword clauses, restriction by named kinds and by
      `element_type`, the warning (asserted with `pytest.warns`) and `SpatialData` for
      several elements, and `as_sdata=True`; the former factory tests are replaced by
      these; the suite passes under `uv run pytest` on the narrowest nodes.
- [ ] `uv run ruff check` and `uv run ruff format --check` pass on the touched paths.
