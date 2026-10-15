# 14: Spatial frame engine with lazy merge

**What to build:** A developer constructs `SpatialFrameEngine` over a GeoDataFrame or a
dask DataFrame, runs `where` filters with the full operator set and projections through
the engine protocol, and calls `merge` with a pandas annotation relation to get an
annotated frame: column-to-column, annotation-wins on collisions, many-to-one, with key
dtypes promoted or refused, and lazy plus shuffle-free on dask. Verified at the engine
seam with no coordinator or handler involved. Spec: Implementation Decisions → Spatial
frame engine and Dask execution; Testing Decisions seam 3; ADR 0008.

**Blocked by:** None (can start immediately).

**Skills:** sidus-dataflow-management, sidus-exceptions, sidus-pytest-conventions,
fixture-backed-probe-runs (for any dask lowering probe)

**Status:** ready-for-agent

- [ ] `SpatialFrameEngine`, `SpatialFrameCompiler`, and its frozen closure artifact live in
      the query backends beside the AnnData engine and are not re-exported from the query
      package; `axis="obs"` is pinned and `axis="var"` raises `SidusValueError` at
      construction; `on_sampleid` returns the plan unchanged.
- [ ] Supported nodes: `Column` (frame columns and the index by name), `Alias`, `Where`
      with every operator, `Logical`, `Agg`, `Select`; `groupby` and `Join` are refused;
      `Agg` yields a scalar that broadcasts in comparisons and mixed projections and a
      one-row result when every projection is scalar.
- [ ] Strict errors through the existing compile-error family: unknown fields, AnnData-only
      facets (`layer_name`, `id_column`, a non-frame `table_key`), table-addressed columns;
      a `Where` on the geometry column refuses with a message naming the handler-side bbox
      path; geometry passes through projections untouched.
- [ ] `SupportsMerge` is a capability protocol in the seam module with one method,
      `merge(other, left_on, right_on, how, data=None)`; `other` is a pandas frame carrying
      `right_on` as column(s); `data=None` means the engine's full frame.
- [ ] Merge semantics: always column-wise (frame index promoted to a column when `left_on`
      names it; never `set_index` or index flags); colliding frame columns dropped before
      merging; frame-side duplicates allowed; a GeoDataFrame keeps its class; one key
      column when the names match, both when they differ; compound keys pass as lists;
      output columns are frame columns, then the annotation key when names differ, then
      labels.
- [ ] Key dtypes are promoted to a common dtype (int32/int64 to int64; string variants to
      one string dtype; a non-categorical annotation key to the frame's known categorical
      dtype), annotation side eagerly and frame side inside the chunk; a pair with no
      promotion raises `MergeKeyTypeError`, a `SidusTypeError` family in the query exception
      module, exported beside its siblings.
- [ ] Dask branch: `merge` dispatches over one pure pandas chunk function; the dask path is
      an explicit `map_partitions` with explicit meta built from the frame's meta and an
      empty prepared `other`; `other` rides as one `Delayed` key, never a literal; output
      npartitions are preserved, divisions unknown, no repartition.
- [ ] Tests in a new backend test module over a GeoDataFrame and a multi-partition dask
      frame from the points factory: node support and every refusal; `Agg` shapes; merge
      semantics above; the dtype promotion table including the unknown-categories dask
      case and the refusal by message; a no-`Shuffle` walk over the optimized merged
      graph; a raising dask scheduler around `merge`; masks, projections, and merge
      results still lazy for dask input.
- [ ] Public docstrings for the engine, the compiler, and the capability protocol; ruff
      check and format pass; targeted pytest nodes pass with warnings as errors.
