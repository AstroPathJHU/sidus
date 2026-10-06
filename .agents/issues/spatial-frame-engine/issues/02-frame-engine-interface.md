# Frame engine interface

Type: grilling
Status: resolved

## Question

What is the spatial frame engine's interface as a `QueryEngine` adapter
(`src/sidus/tools/query/backends/_base.py`) over GeoDataFrame and dask DataFrame?

- One engine over pandas-API-compatible frames, or separate geopandas/dask adapters?
  Is dask-geopandas in play?
- Protocol fit: `QueryEngine.axis` is `Literal["obs", "var"]` — frames have only rows.
  Loosen the protocol, or fix an axis meaning for frame relations?
- What its compiler produces (`CompiledExpr` closures like the AnnData backend, or a
  frame-native artifact), and which IR nodes it supports vs. refuses (`Agg`? ragged
  fields have no frame representation).
- The labeled-container contract it exposes to the coordinator: what `select_masks` /
  `select_data` results are keyed by (index vs. key column) so cross-engine joins can
  align them.
- Scope per charting: frame-column `Where` filtering plus its side of join execution;
  no bbox.

## Answer

Resolved 2026-08-25 (grilling rounds 1–2).

### Engine granularity and names

One engine: `SpatialFrameEngine` (`src/sidus/tools/query/backends/_spatial_frame.py`),
spanning GeoDataFrame and dask DataFrame through the shared pandas API — no per-frame
adapters, no dask-geopandas dependency (not installed; the engine touches no geometry
this effort). Compiler `SpatialFrameCompiler(BaseQueryCompiler[_SpatialFrameExpr])`
producing frozen `_SpatialFrameExpr(CompiledExpr)` closures, mirroring the AnnData
pattern. Laziness is an **interface guarantee**, not an implementation detail: compiled
closures use only operations that stay lazy on dask input; masks, projections, and
merge results come back lazy for dask frames, and materialization is the caller's
choice.

### Axis

The `QueryEngine` protocol keeps `axis: Literal["obs", "var"]` unchanged.
`SpatialFrameEngine` pins `axis="obs"` — meaning the row/instance axis, the
cross-engine join-alignment axis `CompiledExpr.query_axis` already defaults to — and
raises `SidusValueError` at construction on `axis="var"`.

### Node support

- **Supported**: `Column` (plain frame columns, plus the index addressed by name),
  `Alias`, `Where` with the full operator set (upgrading today's equality/`isin`-only
  `_query_anno_table_where`), `Logical`, `Agg`, `Select` (projection + filter).
- **Refused**: `groupby` (as the AnnData backend refuses it) and `Join` (inherited
  `refuse_join` — engines receive join-free sub-plans; the frame engine's join role is
  the merge capability below, never `Join` compilation).
- **`Agg` semantics** mirror AnnData: a reduction over the row axis yields a scalar;
  it broadcasts in `Where` comparisons (`Column("area") > mean(Column("area"))`) and
  in mixed projections (pandas scalar broadcast); a projection of only scalar(s)
  yields a one-row result, never a broadcast column. Raggedness is one case the `Agg`
  node handles elsewhere, not its identity; frame columns are never ragged.
- **Geometry**: passes through projections untouched as data; a `Where` addressing
  the geometry column refuses with an error naming the handler-side bbox path (no
  spatial-predicate compilation this effort, per charting).

### Error posture

Strict. The compiler errors — existing `CompileError`/`CompileLookUpError` family,
log-then-raise — on anything it cannot resolve: unknown fields, AnnData-only facets
(`layer_name`, `id_column`, non-frame `table_key`), and table-addressed columns
(`table_name` set). No silent skips (replacing `_query_anno_table_where`'s
skip-when-`table_name` behavior); tolerant routing, if wanted anywhere, is the
coordinator's job, and engine leniency would mask its routing bugs.

### Join capability

Join execution is a separate narrow capability protocol, `SupportsMerge`
(name derived from the chosen method; final say in spec assembly), with one method:

```python
merge(other, on, how)
```

`other` is the annotation side's labeled result, `on` the frame-side key
(`str | tuple`, matching resolved `left_on`), `how` the resolved policy
(`inner`/`left` in V1). Only `SpatialFrameEngine` implements it; the coordinator
(Coordinator interface ticket) type-checks the capability and invokes it. This is the
precise meaning of the charting decision "frame engine owns join execution": it owns
the merge mechanics over its frame — replacing assign-then-`dropna` — while
`BaseQueryCompiler.refuse_join` stays load-bearing for every engine.

### Labeled-container contract

`select_masks`/`select_data` results are labeled by the resolved join-key values as
the index (named by the key), symmetric with `_SelectEvaluator._index` on the AnnData
side. Execution is column-wise: `merge(on=...)`, never `set_index` on a dask frame,
so no forced shuffle (removing the cost `get_table_annotation` pays today). Final
merged-frame index and row-order guarantees belong to the handler conversion contract
ticket, checked against the probe baseline.

### `on_sampleid`

Pass-through: returns the plan unchanged. Sample restriction lives on the annotation
side today; deliberately **no invariant** that spatial frames are single-sample —
multi-sample annotations in one frame remain permissible and sampleid matching stays
loose. A sampleid-like frame column is filterable through an ordinary `Where`.

## Comments

Grilling round 1 (2026-08-25) settled granularity, axis pinning, closure compilation
with the laziness guarantee, the capability-protocol shape for join execution,
index-labeled results with column-wise merges, and pass-through `on_sampleid`. Two
corrections taken: `Agg` is supported (the node is an axis-valid aggregator;
raggedness is one case it handles, not its identity), and no single-sample wording
may attach to frames.

Round 2 settled scalar-`Agg` output shape (mirror AnnData; no lone-scalar broadcast),
geometry refusal in `Where`, names (`SpatialFrame*`; capability method `merge`), and
the strict error posture.

[Coordinator interface](04-coordinator-interface.md) (2026-08-25) extended the
capability signature to `merge(other, on, how, data=None)`, mirroring
`execute(expr, data=None)`: the coordinator passes the frame sub-plan's filtered
result as `data`, and `None` means the engine's full frame. The engine's merge also
owns annotation-wins column-collision handling (drop the colliding frame column,
never suffix).

[Handler conversion contract](07-handler-conversion-contract.md) (2026-10-06) fixed the
merged output's key columns: exactly one when `left_on == right_on`, **both** kept when
the names differ, so `merge` surfaces the annotation key as a column in that case rather
than consuming it as the alignment index. Frame-side duplicate keys are allowed, so
`merge` must support many-to-one alignment.

[Dask merge execution strategy](09-dask-merge-execution-strategy.md) (2026-10-06) fixed
`merge` as a two-branch dispatcher over one pure pandas `_merge_chunk`: in-memory frames
call it directly, dask frames map it with an explicit `map_partitions` and explicit meta.
Still one engine with no per-frame adapters; the compiled closures stay single-path. The
frame-side "results index-labeled by the join key" wording is softened to "key
addressable by name (column or index name)": the frame engine is always column-wise and
promotes both keys to columns before merging. `other` may be a pandas or dask container.
Key dtypes are promoted to a common dtype inside `merge`; a cross-kind mismatch raises a
new engine-level `SidusTypeError` family (one V1 case).

[Engine output labeling by binding key](10-engine-output-labeling.md) (2026-10-06; ADR
0009): the labeled-container contract is retired on the annotation side too. Engines
label nothing; the coordinator projects the binding key, so `other` is a
`pd.DataFrame | dd.DataFrame` carrying `right_on` as column(s), and the capability is
`merge(other, left_on, right_on, how, data=None)` — the engine is told both keys rather
than reading `right_on` off index names. Column-wise execution is unchanged.
