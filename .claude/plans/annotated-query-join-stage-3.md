# Stage 3 — `SpatialFrameEngine`: the query engine for shapes/points frames

Part of the annotated-query-join plan; read `annotated-query-join.md` §0 Orientation and
§1 Decisions first (risks: §12; append the hand-off note to §13 there). Needs: Stages 0, 1
(not 2 — the resolver plays no part here). Restructured for clarity 2026-08-21; content
unchanged except where marked *new*. **Status: plan only — not launched.**

## Goal

A second `QueryEngine` that evaluates **join-free** `Select` plans against a *SpatialFrame* — a
pandas `DataFrame`, a `GeoDataFrame`, or a dask `DataFrame` — with the same predicate semantics as
the AnnData engine and without realizing dask, so the Stage-4 coordinator can run the frame-side
half of a mixed plan through the engine seam instead of the hand-written `.isin` path in
`handlers/_annotated.py`.

## Scope

In:
- `tools/query/backends/_spatial_frame.py` (new): compiler + engine, modelled on
  `backends/_anndata.py` and the `backends/_base.py` protocol.
- `logging/exceptions/_query.py` (+ `logging/exceptions/__init__.py`): `SpatialFrameLookUpError`.
- `tools/query/_query.py`: `Query.execute(table, axis="obs", sampleid=None)`.
- Tests: new `tests/tools/query/backends/test__spatial_frame.py`; `backends/test__base.py` parity
  parametrized over both engines; one `test__query.py` case for `execute(sampleid=)`.

Out of v1 (behavior in the table below): `Agg`/`groupby` on frames; frame-side `on_sampleid`;
relational joins (already refused at dispatch by the inherited `BaseQueryCompiler.refuse_join`);
spatial predicates/joins; any change to the AnnData engine, the IR, or the resolver.

## Design at a glance

| Piece | Responsibility | Mirrors |
|---|---|---|
| `type SpatialFrame = pd.DataFrame \| GeoDataFrame \| dd.DataFrame` | the engine's data type | `AnnData` |
| `_SpatialFrameExpr(CompiledExpr)` + `is_index: bool` | compiled artifact; whether the field is an index level | `_AnnDataExpr` |
| `_SpatialFrameSelector.resolve(frame, field) -> bool` / `.read(frame, field, *, is_index)` | field → column or index level; read without filtering | `_AnnDataSelector` |
| `_SpatialFrameOperatorEvaluator` | comparison operators on a Series | `_OperatorEvaluator` |
| `_SpatialFrameLogicalEvaluator` | AND/OR via `reduce`, NOT via `~` | `_LogicalEvaluator` |
| `SpatialFrameCompiler(BaseQueryCompiler[_SpatialFrameExpr])` | `compile_column/alias/where/logical/select` | `AnnDataCompiler` |
| `SpatialFrameEngine(QueryEngine[SpatialFrame, _SpatialFrameExpr])` | `select_masks`, `select_data(mask=None)`, `on_sampleid`, `compile`, `execute` | `AnnDataEngine` |

## Semantics (each bullet is a test)

### Field resolution — `compile_column`
- `field` in `frame.columns` → column read `frame[field]`.
- else `field` in `_get_index_name(frame)` (`utils/_utils.py`) → index level: pandas
  `pd.Series(frame.index.get_level_values(field), index=frame.index, name=field)`; dask
  `frame.index.to_series()` (dask carries a single-level index).
- else `SpatialFrameLookUpError(CompileError)` with
  `MISSING_FIELD = "Field %r is neither a column nor an index level of the frame (columns: %s; index: %s)."`.
- Non-frame locator/alignment metadata (`id_column`, `layer_name`, `table_key`, `namespace`, `dtype`,
  `instance_key`, `region_key`, `table_name`) is ignored by the frame-side resolver — say so in the
  `compile_column` docstring.

### Predicates — `compile_where`, `compile_logical`
- eq/ne/gt/lt/ge/le via `operator.*`; IN → `Series.isin`; NOT_IN → `~isin`; BETWEEN →
  `Series.between`; BITWISE_AND/OR → `(s & v) != 0` / `(s | v) != 0`; a no-op value → all-True
  (`all_true(frame)`).
- Every mask is normalized `.fillna(False).astype(bool)` — NA → False, exactly like `_eval_pandas`.
- `Where.value` may be an `Expr` → pairwise Series comparison (index-aligned).
- AND/OR reduce; NOT inverts. Output is aligned to the frame index (pandas) / partitions (dask).

### Select — `compile_select`
- A joined plan is refused before dispatch by the inherited `BaseQueryCompiler.refuse_join`
  (Stage 1) — pin it with one test; do not re-implement it.
- `groupby` → `NotImplementedError` with its own message; an `Agg` anywhere → the inherited
  `NotImplementedError` from `compile_agg`.
- empty plan → the frame itself; where-only → the boolean mask; columns-only →
  `frame.assign(**{label: series})[labels]`; both → `frame[mask].assign(...)[labels]`.
- Output labels follow `CompiledExpr.name` precedence: alias label, else field.

### Engine seam
- `select_masks(expr) -> bool Series | None` (`None` when the plan has no `where`).
- `select_data(expr, mask=None) -> SpatialFrame` (`mask=` stays for protocol parity through Stage 5).
- `on_sampleid(expr, sampleid)` returns the `Select` unchanged (v1 no-op; decision 10).
- `compile` / `execute` exactly as the protocol.

### Laziness (dask)
Compile reads only `frame.columns`, the index names, and `isinstance(frame, dd.DataFrame)`; never
`.compute()`, `len()`, `.head()`, `.to_numpy()`, `set_index`, `repartition`, or a shuffle.
`npartitions` survives masks and projections.

### `Query.execute(table, axis="obs", sampleid=None)` — *new parameter*
`engine = self._engine(table, axis=axis); return engine.execute(engine.on_sampleid(self.root, sampleid))`.
The default keeps today's behavior; an unknown sample leaves the plan unchanged (loose `on_sampleid`).

## Tests (`tests/tools/query/backends/test__spatial_frame.py` unless noted)

- `TestSpatialFrameColumnResolution` — column; index level on pandas and dask; missing →
  `SpatialFrameLookUpError`; locator inputs ignored.
- `TestSpatialFrameWhereEvaluation` — operator matrix (raw params: field, operator, value, expected
  bool list); NA → False; expression right side; the dask result computes equal to pandas (compute
  only inside the test).
- `TestSpatialFrameLogicalEvaluation` — AND / OR / NOT.
- `TestSpatialFrameSelect` — where-only mask aligned; columns-only labeled/aliased with the index
  preserved; both; empty plan → frame; agg/groupby → `NotImplementedError`; GeoDataFrame geometry
  untouched; dask `npartitions` preserved; joined `Select` raises.
- `TestSpatialFrameEngineSeam` — `on_sampleid` no-op; laziness under the raising scheduler
  (`with dask.config.set(scheduler=_forbid):` around compile + graph build; compute afterwards).
- `TestEngineParity` — **semantic parity lives in this stage, not in a cleanup backlog**: the same
  small data as AnnData `obs` and as a pandas frame, the same predicates through both engines —
  eq/ne, gt/ge/lt/le, IN/NOT_IN, BETWEEN, AND/OR/NOT, NA values, categorical values, nullable
  booleans — asserting equal masks wherever the query language promises the same semantics. This is
  the regression lock against drift from `_eval_pandas`.
- `backends/test__base.py` — the protocol-parameter parity test parametrized over `AnnDataEngine`
  and `SpatialFrameEngine`.
- `test__query.py` — `execute(mock_adata, sampleid="test")` narrows like
  `masks_from_query(sampleid=)`; an unknown sample leaves the result unchanged.

Test rules (Ben): no node construction or lambdas inside `pytest.param`; one-line docstrings; each
behavior asserted once at the owning layer; fixtures from `tests/conftest.py` (`mock_points`,
`points_gdf`, `polygon_*`, `mock_adata`) — no ad-hoc ones.

## Verify

`uv run pytest tests/tools/query -q && uv run pytest src/sidus/tools/query -q`; ruff/pylint on
`src/sidus/tools/query src/sidus/logging/exceptions tests/tools/query`; `_spatial_frame.py` stays
well under the 1000-line pylint cap.

## Task breakdown (execution order; one commit per task)

1. **Exception + skeleton** — `SpatialFrameLookUpError`; `_spatial_frame.py` with `SpatialFrame`,
   `_SpatialFrameExpr`, `_SpatialFrameSelector`, `SpatialFrameCompiler.compile_column` /
   `compile_alias`; resolution tests.
2. **Predicates** — the two evaluators, `compile_where` / `compile_logical`; where/logical tests
   including NA → False and dask-equals-pandas.
3. **Select + engine** — `compile_select`, `SpatialFrameEngine`; select/seam/laziness tests;
   `test__base.py` parity.
4. **Parity + facade** — `TestEngineParity`; `Query.execute(sampleid=)` and its test.
5. **Verify and hand off** — full verify, lint, §13 hand-off note.

## Hand-off

`SpatialFrameEngine(frame).select_masks(select)` aligned to the frame (index / partitions);
`select_data(select)` → frame of labeled projections (empty plan → the frame); `Agg`/`groupby` raise
`NotImplementedError`; missing field → `SpatialFrameLookUpError`; joined plans raise at dispatch;
predicate semantics parity-tested against AnnData; `Query.execute(table, axis, sampleid)`.
