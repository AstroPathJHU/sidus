# The data form restricts each read by the kept positions

Type: build
Status: done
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

- [x] The select lowering applies a flat query-axis mask by handing the kept positions to
      the reads; the data form builds no anndata view and the engine no longer touches
      anndata's unused-category setting.
- [x] Every existing engine pin for the filter-only matrix on both axes, the reductions
      under a filter, the kept categories, and the position-pinned reads passes
      unchanged.
- [x] A dask layer projected under a flat filter returns a lazy array with no compute
      call, and a backed matrix projected under a flat filter returns the kept rows only;
      pinned on the engine beside the layer storage pins.
- [x] A multi-column frame under a filter is indexed by the kept rows' source positions;
      the ticket 02 pin returns to that expectation.
- [x] A memory probe over a wide `obs` frame, run outside the test suite, shows a
      one-column projection under a filter no longer scaling with the frame's width; the
      measurement is recorded in the landing comment.
- [x] The select lowering and data selection docstrings describe the read-level
      restriction and the reads that consume it.
- [x] Targeted pytest on the engine, query wrapper, tables handler, and query-API tests
      passes; ruff check and format pass on every touched file.

## Comments

- 2026-10-23: Landed. The compiler's select lowering reads a flat query-axis mask once on
  the whole table and runs the projection on the table paired with the kept positions;
  only the leaf column reads consume the pairing (a metadata column, an axis index read
  by name, a ragged field, and an `obsm` or `varm` store aligned to the query axis by
  their rows; a layer by rows on `obs` or columns on `var`; a position-pinned feature at
  its pinned position, with the positions taken before the read densifies). A store of
  the other axis is read whole, as the view left it. The data form builds no anndata
  view on the query axis and the select lowering no longer touches anndata's
  unused-category setting; the opposite-axis restriction keeps its view and its
  setting. A multi-column frame under a filter is indexed by the kept rows' source
  positions again. Owning pins: `tests/tools/_query/backends/test__anndata.py::TestLayerStorageTypes`
  (`test_the_read_is_flat_for_a_feature_and_holds_the_kept_rows_when_backed`, renamed
  from the backed flat-read pin and extended with the filter-only matrix and a pinned
  feature under a filter, on an `h5py` dataset and a `CSRDataset`;
  `test_the_layer_stays_lazy_and_holds_the_kept_rows_when_dask_is_filtered`, under the
  `refuse_compute` scheduler) and
  `TestSelectEvaluation::test_one_frame_is_returned_when_several_columns_are_projected`
  (index back to the source positions). The filter-only matrix, reduction, kept
  category, and position-pinned pins pass unchanged. Memory probe (outside the suite,
  `tracemalloc` peak, 2M-row `obs` frame, `score` projected under `group == "A"`, a
  quarter of the rows kept; "before" reruns the ticket 02 view over the same compiled
  projection): 31 columns, 308.9 MB before against 8.0 MB after; 3 columns, 197.1 MB
  before against 8.0 MB after. The after peak is the mask and the kept column and does
  not change with the frame's width; the before peak also carries the view's copy of
  the 2M-row string index.
