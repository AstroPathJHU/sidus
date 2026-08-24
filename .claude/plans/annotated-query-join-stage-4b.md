# Stage 4B — lazy points/dask broadcast join + sort fix

Part of the annotated-query-join plan; read `annotated-query-join.md` §0 Orientation and
§1 Decisions first (risks: §12; append the hand-off note to §13 there). Needs: Stage 4A.
**Status: plan only — not launched.** The coordinator's split is `partition_select` (Stage 4A,
revised 2026-08-21 — no `_SplitPlan` type); this stage only adds the dask branch to `_merge` and
the no-compute guarantees.

Extend the Stage 4A coordinator to dask points without changing its plan semantics. The SpatialFrame side may
contain ≥100M rows and must remain lazy throughout handler construction/resolution and query graph building.
The right-hand AnnData projection is intentionally an in-memory `pd.DataFrame` expected to fit in memory and
is broadcast to each dask partition; v1 does not support an independently huge/lazy annotation table.

`_merge`: add the dask branch. For key-in-index use `frame.index.to_series()` for membership and
`left_index=True`; otherwise use `left_on=join.left.field`; table result stays `right_index=True`.
`dd.merge(left, table_result, ..., how=how)` must remain the blockwise broadcast path: no `set_index`, shuffle,
`repartition`, `compute`, `head`, `len`, or conversion of the left frame. Keep `npartitions`. Extend
`_restore_attrs` with `out.attrs.update(frame.attrs)` for SpatialData dask objects (direct attrs assignment
raises on its accessor). Zero-column table results use the dask-safe Series/index membership route, never
`dd.Index.isin`.

`PointsHandler.get_points_tables` (`:234-243`): remove the `len(index)` size sort and iterate resolver order
(Decision 7 in §12). Do not promise a new global row-order contract for dask; preserve partitioning and values.

Tests: build the points table inline from factories (module-level helper if reused >2×):
`ids = sorted(sdata["test_points"]["instance_id"].unique().compute().tolist());
sdata["test_points_table"] = create_anndata(AnnDataConfig(sampleid="test", dtype="rna",
regions="test_points", instance_key="instance_id", instance_ids=ids, n_cells=len(ids),
obs_cols={"point_score": [float(i) for i in ids]}))`.

The no-compute guard covers the **entire public path that could touch the SpatialFrame**, not only the final
method: with an explicit `bbox` (so bounds are not computed), enter `with dask.config.set(scheduler=_forbid):`
before handler construction/resolution, build the handler, resolve/get `get_points_tables()`, and exit the
block before computing results for assertions. If some test fixture must compute unique ids to construct the
small AnnData table, do that before entering the guard. Assert graph construction succeeds, `npartitions` is
unchanged, attrs survive, annotation values are correct after compute, categorical→int join keys align, table
predicates restrict rows, left projection keeps unmatched rows as NA, and `get_points_tables` follows resolver
order without calling `len`/compute. A collision with an existing point-frame column raises before graph merge.

Verify: `uv run pytest tests/tools/handlers tests/tools/elements tests/tools/query -q`; `uv run pytest
tests/plotting -q`; `uv run pytest tests -q -m "not slow"`; ruff/pylint on `_annotated.py` and its test.

## Task breakdown (execution order; one commit per task)

1. **Dask merge branch** — `_merge` dask path (`left_index=True` via `index.to_series()` membership,
   else `left_on`; `right_index=True`; blockwise broadcast, no shuffle), `_restore_attrs` dask branch;
   points↔table join tests with the inline factory table.
2. **No-compute guard + order** — `get_points_tables` iterates resolver order (drop the `len` sort);
   the raising-scheduler test over the whole public path; collision-before-merge test.
3. **Verify and hand off** — suites above, lint, §13 note.

Hand-off: `get_shapes()`/`get_points_tables()` caller contract unchanged; shapes and lazy points both use the
engine-based coordinator; dask left side is never realized/shuffled; small pandas annotation result is
broadcast; resolver order replaces the computing points-size sort; `_annotated.py` no longer imports
`TablesHandler`; `mask=` has no handler callers but remains API-compatible through Stage 5.
