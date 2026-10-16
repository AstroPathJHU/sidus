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

**Status:** done

- [x] `SpatialFrameEngine`, `SpatialFrameCompiler`, and its frozen closure artifact live in
      the query backends beside the AnnData engine and are not re-exported from the query
      package; `axis="obs"` is pinned and `axis="var"` raises `SidusValueError` at
      construction; `on_sampleid` returns the plan unchanged.
- [x] Supported nodes: `Column` (frame columns and the index by name), `Alias`, `Where`
      with every operator, `Logical`, `Agg`, `Select`; `groupby` and `Join` are refused;
      `Agg` yields a scalar that broadcasts in comparisons and mixed projections and a
      one-row result when every projection is scalar.
- [x] Strict errors through the existing compile-error family: unknown fields, AnnData-only
      facets (`layer_name`, `id_column`, a non-frame `table_key`), table-addressed columns;
      a `Where` on the geometry column refuses with a message naming the handler-side bbox
      path; geometry passes through projections untouched.
- [x] `SupportsMerge` is a capability protocol in the seam module with one method,
      `merge(other, left_on, right_on, how, data=None)`; `other` is a pandas frame carrying
      `right_on` as column(s); `data=None` means the engine's full frame.
- [x] Merge semantics: always column-wise (frame index promoted to a column when `left_on`
      names it; never `set_index` or index flags); colliding frame columns dropped before
      merging; frame-side duplicates allowed; a GeoDataFrame keeps its class; one key
      column when the names match, both when they differ; compound keys pass as lists;
      output columns are frame columns, then the annotation key when names differ, then
      labels.
- [x] Key dtypes are promoted to a common dtype (int32/int64 to int64; string variants to
      one string dtype; a non-categorical annotation key to the frame's known categorical
      dtype), annotation side eagerly and frame side inside the chunk; a pair with no
      promotion raises `MergeKeyTypeError`, a `SidusTypeError` family in the query exception
      module, exported beside its siblings.
- [x] Dask branch: `merge` dispatches over one pure pandas chunk function; the dask path is
      an explicit `map_partitions` with explicit meta built from the frame's meta and an
      empty prepared `other`; `other` rides as one `Delayed` key, never a literal; output
      npartitions are preserved, divisions unknown, no repartition.
- [x] Tests in a new backend test module over a GeoDataFrame and a multi-partition dask
      frame from the points factory: node support and every refusal; `Agg` shapes; merge
      semantics above; the dtype promotion table including the unknown-categories dask
      case and the refusal by message; a no-`Shuffle` walk over the optimized merged
      graph; a raising dask scheduler around `merge`; masks, projections, and merge
      results still lazy for dask input.
- [x] Public docstrings for the engine, the compiler, and the capability protocol; ruff
      check and format pass; targeted pytest nodes pass with warnings as errors.

## Comments

Implemented 2026-10-15. Behaviours landed and their owning test nodes, in
`tests/tools/query/backends/test__spatial_frame.py` unless named otherwise; a `frame`
parametrized node runs over the GeoDataFrame and the two-partition dask points frame, which
carry identical literal columns:

- Construction pins `obs` and refuses `var`; `on_sampleid` returns the plan unchanged:
  `TestEngineConstruction`, `TestSelectEvaluation::test_the_plan_is_returned_unchanged_when_a_sampleid_is_given`.
  The seam's parameter check in `test__base.py` now runs over both engines.
- Column, index by name, column wins, alias; every refusal by message (facets, table-addressed,
  unknown field, geometry `Where`) and geometry pass-through: `TestColumnSelection`,
  `TestWhereEvaluation`.
- The full operator table plus the no-op, connectives, and `Agg` scalar, broadcast, one-row and
  not-a-mask shapes: `TestWhereEvaluation`, `TestLogicalEvaluation`, `TestAggEvaluation`.
- `Select` filters then projects; a filter-only plan is the whole filtered frame; `groupby` and
  `Join` refused at every entry point: `TestSelectEvaluation`, `TestEngineRefusesJoinedPlans`.
- Merge semantics (one or both key columns, index promotion, annotation-wins, many-to-one,
  compound keys, `left`, `data=`): `TestMergeSemantics`.
- The promotion table, the known and unknown dask categorical cases, and the refusal by
  message: `TestMergeKeyPromotion`.
- No `Shuffle` in the optimized graph, npartitions preserved, divisions cleared, a raising
  scheduler around `merge`, masks, projections and reductions lazy: `TestDaskExecution`.

Two readings the spec left implicit, now recorded in its Spatial frame engine section: the
frame's dtype is the common dtype for string variants and a known categorical (the frame side is
cast only to widen an integer or to resolve an unknown dask categorical, which takes the
annotation key's dtype per chunk); and a plan filters before it projects, with a filter-only
plan returning the whole filtered frame as the coordinator's whole-frame semantics require.
`_merge_chunk` keeps the spec's five-argument signature: the frame key is cast to the
annotation key's dtype, which the engine promoted eagerly, so no cast mapping rides into
the graph.

Code review (standards, spec, science) added four behaviours, each pinned in the module:
annotation keys outside a categorical frame key's categories are dropped before the cast,
so a null frame key never binds them (`TestMergeKeyPromotion::test_out_of_category_keys_match_nothing_when_the_frame_key_is_categorical`);
integers promote to nullable `Int64` when either side is nullable, unsigned 64-bit keys are
refused, and an unknown dask categorical binds only a string annotation key
(`TestMergeKeyPromotion`); the dask meta is built on a non-empty stand-in so a `left` merge
reports the float label dtype unmatched rows produce
(`TestDaskExecution::test_the_meta_reports_the_computed_label_dtype_when_the_policy_differs`);
and `select_data`'s `mask=` applies to the whole frame before the plan runs
(`TestSelectEvaluation::test_the_mask_restricts_the_full_frame_when_given_beside_a_filter`).
`merge`'s signature is checked against `SupportsMerge` in `test__base.py`. Not taken, by
the spec's grain-rule decision: `validate="many_to_one"` inside the chunk, since the
coordinator enforces annotation-key uniqueness eagerly and the chunk never validates.

2026-10-16, decided with Ben: a string categorical annotation key against an unknown dask
categorical was refused, though the promotion branch meant to accept it. On pandas 3
`is_string_dtype` is false for every categorical, so the guard returned before the
categorical branch ran. The guard now reads the key's kind through `_key_kind`, which looks
through a categorical to its categories, and the key binds with its categories' dtype
(`TestMergeKeyPromotion::test_the_frame_key_takes_the_annotations_dtype_when_its_categories_are_unknown[string-categorical]`).
The module was consolidated in the same pass; the `mask=` pin above now lives in
`TestSelectEvaluation::test_the_projection_reads_the_selected_rows_when_the_plan_filters`.
