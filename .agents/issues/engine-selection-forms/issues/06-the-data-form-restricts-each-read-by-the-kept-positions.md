# The data form restricts each read by the kept positions

Type: build
Status: ready-for-agent
Blocked by: 04, 05
Skills: sidus-dataflow-management, sidus-pytest-conventions, sidus-documentation, sidus-uv-commands, fixture-backed-probe-runs

## What to build

An analyst projecting one column under a filter on a table with a wide `obs` frame pays
for that column's kept rows and nothing else. The compiler's select lowering evaluates a
flat mask aligned to the query axis once against the table, then runs the projection
against the table paired with the kept positions. Only the leaf reads consume the pairing:
a metadata column is indexed by its rows, a layer by rows on `obs` or columns on `var`, a
position-pinned feature by rows at its pinned position, and a ragged field by its rows.
The filter's own reads see the full table. No anndata view is built on the data form, so
the unused-category override goes with it; an indexed categorical keeps its categories on
its own. A sparse or backed matrix under a filter reads the kept rows only and a dask
layer stays lazy. A multi-column frame under a filter is indexed by the kept rows'
positions in the source table, as it was before ticket 02. The spanning, ragged, and wide
mask paths, the table form, and the opposite-axis relation restriction are untouched. The
select lowering and data selection docstrings describe the read-level restriction.

## Acceptance criteria

- [ ] The select lowering applies a flat query-axis mask by handing the kept positions to
      the reads; the data form builds no anndata view and the engine no longer touches
      anndata's unused-category setting.
- [ ] Every existing engine pin for the filter-only matrix on both axes, the reductions
      under a filter, the kept categories, and the position-pinned reads passes
      unchanged.
- [ ] A dask layer projected under a flat filter returns a lazy array with no compute
      call, and a backed matrix projected under a flat filter returns the kept rows only;
      pinned on the engine beside the layer storage pins.
- [ ] A multi-column frame under a filter is indexed by the kept rows' source positions;
      the ticket 02 pin returns to that expectation.
- [ ] A memory probe over a wide `obs` frame, run outside the test suite, shows a
      one-column projection under a filter no longer scaling with the frame's width; the
      measurement is recorded in the landing comment.
- [ ] The select lowering and data selection docstrings describe the read-level
      restriction and the reads that consume it.
- [ ] Targeted pytest on the engine, query wrapper, tables handler, and query-API tests
      passes; ruff check and format pass on every touched file.
