# The `SpatialData` form is consistent across kinds and computes only what it must

Type: build
Status: ready-for-agent
Blocked by: 03, 04
Skills: sidus-dataflow-management, sidus-spatial-coordinate-systems, sidus-pytest-conventions, sidus-documentation, sidus-uv-commands

## What to build

An analyst asking for a `SpatialData` gets one that is consistent across every element
kind it holds and lazy where the inputs allow. A points frame whose source has a named
index gets it back per partition, lazily, with unknown divisions. A table annotating a
labels element that was cropped to a bounding box keeps only the rows whose instance key
is among the ids of the crop, read at the scale read (the finest of a multiscale result);
uncropped labels restrict nothing. An element queried with no clauses and no configured
box keeps every instance, so its table is not restricted and nothing is computed for it:
`query(sdata, "pt15", as_sdata=True)` with no clauses leaves the points lazy. When a
points frame does restrict its table, only its binding key values are computed, not the
whole frame or its index.

## Acceptance criteria

- [x] In the `SpatialData` form a points frame with a named source index comes back with
      that index, restored per partition, and stays lazy under `refuse_compute`.
- [x] A table annotating a labels element cropped by a box in the same result holds only
      the rows of the ids present in the crop; with no box the table keeps its own
      subset. Pinned with the synthetic builders' labels and a table annotating them.
- [x] An element with no clauses and no configured box skips the restriction of its
      table; `ElementHandler.query(as_sdata=True)` with no clauses on a sample holding
      multi-partition points runs under `refuse_compute`.
- [x] When a points frame restricts its table (a filter or a box), only the key column is
      computed; pinned by spying on compute with the mocking guide's pattern and by the
      table holding only the surviving instances.
- [x] The `as_sdata` docstrings on `query` and `ElementHandler.query` describe the four
      behaviors above.
- [x] Targeted pytest on the element handler and query-API tests passes; ruff check and
      format pass on every touched file.
