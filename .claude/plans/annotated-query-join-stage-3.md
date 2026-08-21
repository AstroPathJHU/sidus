# Stage 3 — `SpatialFrameEngine` (pandas / GeoDataFrame / dask) + `Query.execute(sampleid=)`

Part of the annotated-query-join plan; read `annotated-query-join.md` §0 Orientation and
§1 Decisions first (risks: §12; append the hand-off note to §13 there). Needs: Stages 0, 1.

New `tools/query/backends/_spatial_frame.py` (model on `_anndata.py`/`_base.py`):
`type SpatialFrame = pd.DataFrame | GeoDataFrame | dd.DataFrame`; `_SpatialFrameExpr(CompiledExpr)` (+`is_index`);
`_SpatialFrameSelector.resolve(frame, field) -> is_index` (raises `SpatialFrameLookUpError` when missing) and
`.read(frame, field, *, is_index)` (column → `frame[field]`; index level → pandas
`pd.Series(index.get_level_values(field), index=frame.index, name=field)`, dask `frame.index.to_series()`);
`_SpatialFrameOperatorEvaluator` (eq/ne/gt/lt/ge/le via `operator.*`, IN → `isin`, NOT_IN → `~isin`, BETWEEN →
`between`, BITWISE_AND/OR → `(s & v) != 0`/`(s | v) != 0`; `all_true(frame)`; result `.fillna(False).astype(bool)`
— NA → False like `_eval_pandas`); `_SpatialFrameLogicalEvaluator` (AND/OR via reduce, NOT via `~`);
`SpatialFrameCompiler(BaseQueryCompiler[_SpatialFrameExpr])` with `compile_column/alias/where/logical/select`
(`compile_agg` inherits `NotImplementedError`; `compile_select` first refuses any non-empty `Select.joins`, then
refuses groupby with its own message; empty plan → the frame; where-only → mask; columns-only →
`frame.assign(**{label: series})[labels]`; both → `frame[mask].assign(...)[labels]`).
`SpatialFrameEngine(QueryEngine[SpatialFrame, _SpatialFrameExpr])` has `select_masks(expr) -> bool Series | None`,
`select_data(expr, mask=None) -> SpatialFrame` (`mask=` remains for protocol/API parity through Stage 5),
`on_sampleid` = no-op returning the Select, `compile`/`execute`.

Column resolution: `field` in columns → column; in `_get_index_name(frame)` → index level; else
`SpatialFrameLookUpError`; non-frame locator/alignment metadata such as `id_column/layer_name/table_key/namespace/dtype`,
`instance_key`, `region`, and `table_name` are ignored by the frame-side field resolver (documented). `Where.value`
may be an `Expr` (pairwise Series comparison). Laziness: compile reads only `columns`, index names,
`isinstance(frame, dd.DataFrame)`; never `.compute()`, `len()`, `.head()`, `.to_numpy()`, `set_index`,
`repartition`, shuffle. A relational `Join` reaching this engine is a compile error, never a no-op.
`logging/exceptions/_query.py` (+`__init__`): `SpatialFrameLookUpError(CompileError)`,
`MISSING_FIELD = "Field %r is neither a column nor an index level of the frame (columns: %s; index: %s)."`.
`_query.py`: `execute(self, table, axis="obs", sampleid: str | None = None)` → engine built, then
`engine.execute(engine.on_sampleid(self.root, sampleid))` (default keeps today's behavior).

Tests: new `tests/tools/query/backends/test__spatial_frame.py` — `TestSpatialFrameColumnResolution` (column,
index level pandas+dask, missing → `SpatialFrameLookUpError`, locator inputs ignored);
`TestSpatialFrameWhereEvaluation` (operator matrix with expected bool lists as raw params; NA → False;
expression right side; dask computes equal to pandas — compute only in the test);
`TestSpatialFrameLogicalEvaluation`; `TestSpatialFrameSelect` (where-only mask aligned; columns-only
labeled/aliased, index preserved; both; empty plan → frame; agg/groupby → `NotImplementedError`;
GeoDataFrame geometry untouched; dask `npartitions` preserved; joined `Select` raises);
`TestSpatialFrameEngineSeam` (`on_sampleid` no-op; laziness with the raising scheduler).
`backends/test__base.py:15-27` parity test parametrized over `AnnDataEngine` and `SpatialFrameEngine`.
`test__query.py`: `execute(mock_adata, sampleid="test")` narrows like `masks_from_query(sampleid=)`; unknown
sample → unchanged.

Add semantic parity tests **in this stage**, not as a cleanup backlog: build equivalent small data in AnnData
`obs` and a pandas frame and run the same supported predicates through both engines. Cover eq/ne, gt/ge/lt/le,
IN/NOT_IN, BETWEEN, AND/OR/NOT, NA values, categorical values, and nullable booleans; assert equivalent masks
where the query language promises the same semantics. This is the regression lock that prevents the new
backend from drifting from `_eval_pandas`/AnnData behavior.

Verify: `uv run pytest tests/tools/query -q && uv run pytest src/sidus/tools/query -q`; ruff/pylint on
`src/sidus/tools/query src/sidus/logging/exceptions tests/tools/query`.

Hand-off: `SpatialFrameEngine(frame).select_masks(select)` aligned to the frame (index / partitions);
`select_data(select)` → frame of labeled projections (empty plan → the frame); spatial-frame `Agg`/`groupby`
raise `NotImplementedError`; missing field → `SpatialFrameLookUpError`; relational joins raise if executed
directly; supported predicate semantics are parity-tested against AnnData; `Query.execute(table, axis, sampleid)`.
