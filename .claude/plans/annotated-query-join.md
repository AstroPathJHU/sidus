# Plan: route shapes/points annotation joins through the query engine (2026-08-18)

Multi-session, multi-agent roadmap. Canonical copy for future sessions lives in the repo at
`.claude/plans/annotated-query-join.md`; append a hand-off note there at the end of every stage.
Owner: Ben (beng1290). Status: **awaiting Ben's review — no stage started.**

## 0. Orientation (read at the start of EVERY stage)

**Why.** `src/sidus/tools/handlers/_annotated.py` predates the Aug-13/15 query rework. It re-runs the
resolver (`TablesHandler.from_inputs(sdata, tables=T, column=<IR>, where=<IR>)`), hand-aligns with
`get_table_keys` + `anno.loc[obs[instance_key], labels] = values`, inner-joins with `dropna`, and
`_query_anno_table_where` assumes `where` is one bare `Where`. Verified on `tests/_helpers_tests._mock_sdata()`:
mixed plans (`column=["phenotype","total_counts"]`) fail inside the second resolver pass; a logical where
(`where={"phenotype":[...],"immune":True}`) raises `'Join' object has no attribute 'column'`; an `Agg`
where raises; points annotated by a table cannot work (dask `.loc[...] =` unsupported). The resolver
already produces a single mixed plan per element (columns bound per `Column.table_name`), so the handler
must become a coordinator over two engines, as `backends/_base.py` anticipates.

**Naming.** *SpatialFrame* = the shapes `GeoDataFrame` or the points dask `DataFrame` (a SpatialData
spatial element held as a frame) — never AnnData `obs`/`var`. Everything "spatial-frame-side" refers to it;
"table-side" refers to the annotating AnnData table.

**Repo facts.** `uv run ...` for all Python. CRLF files (keep CRLF!): `handlers/_annotated.py`,
`elements/_request_parsers.py`, `tests/_helpers_tests.py`, `tests/tools/handlers/test__annotated.py`;
`tools/query/**` and `tests/tools/query/**` are LF. Invoke `sidus-python-conventions` (src),
`sidus-pytest-conventions` (tests), `sidus-documentation` (docstrings) before editing. Ben's test rulings
(`.claude/memories/query-docs-tests-conventions.md`): no IR-node construction/lambdas inside `pytest.param`
(raw grammar dicts/lists fine); one-line test docstrings; each behavior asserted once at the layer that owns
it; entry points test only what they add. Lint: `uv run ruff check`, `uv run pylint` (`too-many-lines`=1000;
`_expr.py` is 924 lines, `backends/_anndata.py` 972 — add nothing bulky, never add a disable). Sphinx is
nitpicky with autoapi: every `:class:`~.X`` must resolve. Baseline: `uv run pytest tests/tools/query
tests/tools/handlers/test__annotated.py tests/tools/elements/test__request_parsers.py -q` → 381 passed.
Ben reviews each stage's diff before commit (never commit unprompted); one stage = one branch/commit.

**Fixed contracts (do not change).**
- Element/table selection: `_AnnotationParser._parse_queries` (`elements/_request_parsers.py:434-467`),
  `_split_direct_element_matches` (`:415-432`), `_get_annotation_target_from_tables` (`:374-413`),
  `RegionTableMatchOrder` (`:298-306`), `_check_region_table_keys` (`:334-372`),
  `ElementCandidate.is_table_valid` (`elements/_request_set.py:85-103`).
- Engine seam: `query/backends/_base.py:35-76` (labeled containers; cross-engine joins live above engines).
  AnnData projection labeling by `Column.instance_key`: `_SelectEvaluator._index/_project_single_column/project`
  (`backends/_anndata.py:652-719`); `on_sampleid` is loose (`:887-905`). AnnData engine behavior unchanged.
- Handler entry points/output: `ShapesHandler.get_shapes()` (`_annotated.py:170-178`; callers
  `plotting/_spatial/_spatial_layers.py:126`, `tools/spatial.py:42`) and `PointsHandler.get_points_tables()`
  (`:234-243`; caller `_spatial_layers.py:158`) return `dict[element_id -> GeoDataFrame | dd.DataFrame]`
  with projected labels as columns and index reset by `_reset_index` (`:32-36`).

**Verified facts shaping the design.**
1. `AnnDataEngine.execute(Select(column=(Column(f, instance_key="cell_id"),), where=...))` → `pd.Series`
   indexed by `obs["cell_id"]`; two columns → `pd.DataFrame`; where-only → positional `np.ndarray`. Index is a
   `CategoricalIndex` when the obs key is categorical (fixtures) → cast to `idx.categories.dtype` before merge.
2. `dd.merge(ddf, small_pdf, left_on=key | left_index=True, right_index=True, how=...)` = blockwise broadcast
   merge, keeps `npartitions`, no shuffle; right side must be a DataFrame; `left_on`+`right_index` keeps the
   left index. `dd.Index.isin` fails; `ddf.index.to_series().isin(...)` works.
3. `merge`/`join` DROP `.attrs` on GeoDataFrame and dask (transforms live there — plotting reads them via
   `get_transformation`); boolean row selection keeps attrs. Restore after every merge (`out.attrs = dict(frame.attrs)`
   pandas; `out.attrs.update(frame.attrs)` dask — assignment raises on spatialdata's accessor).
4. `len(ddf.index)` computes → `get_points_tables()`'s sort (`_annotated.py:238-240`) is a compute site.
5. Laziness guard: `with dask.config.set(scheduler=_forbid): ...` where `_forbid(dsk, keys, **kw)` raises
   `AssertionError`; graph building passes, `len/head/compute` raise; compute after the block.
6. Test factories already cover points↔table: `tests/_factories.py` `PointsConfig`/`create_points`
   (dask, `instance_key="instance_id"`, values `rng.integers(0,10)`), `AnnDataConfig(regions=, instance_key=,
   instance_ids=, n_cells=, obs_cols=)`/`create_anndata` (writes `spatialdata_attrs`; ids stored as
   `pd.Categorical`), `copy_and_update_anndata`; helpers `_mock_sdata`, `_mock_sdata_misaligned`
   (`tests/_helpers_tests.py`); fixtures `mock_points`, `points_gdf`, `polygon_*`, `mock_sdata`,
   `mock_sdata_misaligned`, `mock_adata`, `mock_adata_awkward` (`tests/conftest.py`; autouse sync dask
   scheduler). A points-annotating table is `create_anndata(AnnDataConfig(sampleid="test", dtype="rna",
   regions="test_points", instance_key="instance_id", instance_ids=<sorted unique ids>, n_cells=len(ids),
   obs_cols={...}))` added to the sdata (many points per instance; categorical(int) key vs int64 column).

## 1. Decisions (Ben, 2026-08-18) — fixed, do not relitigate
1. Mixed plans (spatial-frame-held + table-held columns/predicates in one Query) fully supported.
2. Join strictly on the instance key (same name both sides; found by resolver rank). Table rows restricted
   "fuzzily": `region_key == element_id` only when the table's `region` attr lists the element AND the
   column exists; sample restriction only via loose `on_sampleid`. Resolver's element/table selection is a
   contract (bugs may be reported; out of scope).
3. `how` lives in the IR (user key `how=`); v1 = `inner` (default) + `left`. WHERE is post-join (SQL):
   a user table predicate drops unmatched rows under `left` too; `how` changes only the projection merge.
4. Points↔tables supported; dask (≥100M rows) is NEVER realized — broadcast `dd.merge` on the key column,
   no `set_index`/shuffle/`compute`; fix the `get_points_tables` size sort.
5. New spatial-frame `QueryEngine` (`backends/_spatial_frame.py`) over pandas/GeoDataFrame/dask via `BaseQueryCompiler`;
   spatial-frame `on_sampleid` is a no-op in v1 (the element is the sample selection); spatial-frame `Agg`/`groupby` may
   raise `NotImplementedError` in v1.
6. Cross-side predicates: v1 AND-split (top-level AND flattened; table-only subtrees → table sub-plan;
   spatial-frame-only → spatial-frame engine; subtrees mixing sides under OR/NOT → `NotImplementedError`). v2 = coordinator
   mask algebra (key-labeled masks, `& | ~` after alignment, unmatched → False, semantics per `how`).
7. Table sub-plan runs `Query` directly on `sdata[table_name]`; no second resolver pass, no per-element
   `TablesHandler`. `TablesHandler.masks_from_query/get_data` stay the table-only surface; `mask=` becomes
   removable (Stage 5).
8. IR: rename the logical combinator `Join` → `Logical` (Stage 0); new relational `Join` pydantic `Expr`
   node (`table_name`, `on`, `region_key`, `how: JoinType`) on `Select.joins: tuple[Join, ...]` (≤1 in v1);
   parser stores an unbound `Join(how=)`; resolver completes it; the coordinator stamps
   `Column.instance_key=join.right_on` on the table sub-plan (engine unchanged). `Column.table_name` stays the
   per-column qualifier.
9. Coordinator lives in `_annotated.py`; caller-facing output contract unchanged.
10. Multi-session/multi-agent staged plan; hand-off notes per stage; spatial joins/aggregations are v2
    backlog (the `Join` node is the seam) — out of scope if hard.

## 2. Stage map

| Stage | Goal | Main files | Needs | Hand-off |
|---|---|---|---|---|
| 0 | Rename logical `Join` → `Logical` | `tools/query/*`, tests, `.claude/memories/query-module-map.md` | — | `Logical`, `_ClauseT.LOGICAL`, `dsl.logical`, `compile_logical`; names `Join/join/compile_join` free |
| 1 | Relational `Join`, `JoinType`, `how=` grammar, `Select.joins`, `Query.join/with_join`, dsl `join` | `_types.py`, `_expr.py`, `_parser.py`, `_query.py`, `dsl.py`, `_compiler.py`, `dataconst.py`, tests | 0 | IR + facade surface for joins; engines ignore joins |
| 2 | Resolver binds `Join(table_name, on, region_key)` at attachment | `elements/_request_parsers.py`, tests | 1 | `element.query.join` bound whenever a table column is bound |
| 3 | `SpatialFrameEngine`/`SpatialFrameCompiler` (pandas/GeoDataFrame/dask, lazy); `Query.execute(sampleid=)` | `backends/_spatial_frame.py`, `exceptions/_query.py`, `_query.py`, tests | 0,1 | spatial-frame-side masks/projections; sample-restricted table execution |
| 4 | Coordinator in `AnnotatedHandler` (shapes + lazy points), sort fix, tests | `handlers/_annotated.py`, tests | 1,2,3 | join path live; `TablesHandler`/`mask=` unused by handler |
| 5 | Remove `mask=`, docs (docstrings, `%{how}s`, AGENTS.md, memories), backlog | query backends/facade, `_tables.py`, docs | 4 | clean surface; v2 backlog recorded |

Per stage: tests green → ruff/pylint clean on touched files → hand-off note appended to §8 of the repo
copy → Ben reviews → commit.

## 3. Stage 0 — rename the logical combinator `Join` → `Logical`
Pure rename + doc/cross-ref sweep; behavior identical.

`tools/query/_expr.py`: `_ClauseT.JOIN="join"` (`:64`) → `LOGICAL="logical"` (Stage 1 re-adds `JOIN`);
`walk_filtered` annotation (`:131`); `PredicateExpression.__and__/__or__/__invert__` (`:432-442`) build
`Logical`; `class Join(PredicateExpression)` (`:671`) → `class Logical`, `kind: Literal[_ClauseT.LOGICAL]`,
`_normalize_join` → `_normalize_operator`; keep the method name `safe_join` and its doctests (`Logical.safe_join`)
— option: rename to `Logical.combine` if Ben prefers, callers are only `Select._normalize_clause` (`:869-870`),
`_parser.py:102,132,134,168`, `_query.py:397`; unions (`:912-921`) `Predicate = Where | Logical | Agg`,
`Expression = Column | Alias | Where | Logical | Agg`; `model_rebuild` tuple (`:923`).
`_types.py` docstrings (`:62,67`); `_parser.py` import (`:27`), `safe_join` sites, docstrings (`:8,124`);
`_query.py` import (`:36`), `_clause_labels` (`:197`), `walk_query` annotation (`:259`), `masks_from_query`
(`:397`), docstrings ("a logical node flattens"); `_compiler.py` import (`:23`), `compile_join` (`:176-182`) →
`compile_logical(self, expr: Logical)`; `backends/_anndata.py` import (`:30`), `compile_join` (`:771`) →
`compile_logical` (keep "join axis" wording — it names the key axis); `dsl.py` `join()` (`:168-187`) →
`logical(operands, operator=LogicalOperator.AND)`, `and_/or_/not_` return `Logical`; `__init__.py` exports
`Logical`/`logical` (drop `Join`/`join`), module docstring (`:4`); `.claude/memories/query-module-map.md`.
Sweep: `grep -rn -E "\bJoin\b|\bjoin\(|compile_join" src/sidus/tools/query tests/tools/query` → no hits.

Tests (rename only): `tests/tools/query/test__expr.py` (`:22,42,332-336,373,483,527-537` — expected names
"Logical"/"logical", `TestJoinConstruction` → `TestLogicalConstruction`, `TestSafeJoin` keeps its name),
`test__parser.py:19,126,141`, `test__query.py:12,184`, `test__compiler.py:16,50-53,176`, `test_dsl.py:5,7,
47-80,109`, `backends/test__anndata.py:562` (`TestJoinEvaluation` → `TestLogicalEvaluation`; docstrings at
`:516-519,581,617-622` say "logical").

Verify: `uv run pytest tests/tools/query -q` (340 passed, unchanged); `uv run pytest src/sidus/tools/query -q`
(doctests); `uv run pytest tests/tools/elements tests/tools/handlers tests/plotting/_spatial -q`;
`uv run ruff check src/sidus/tools/query tests/tools/query`; `uv run pylint src/sidus/tools/query tests/tools/query`.

Hand-off: `Logical(operands, operator, kind="logical")`, `Logical.safe_join`, `dsl.logical`, `and_/or_/not_`
unchanged, `BaseQueryCompiler.compile_logical`, `AnnDataCompiler.compile_logical`; nothing named `Join`.

## 4. Stage 1 — relational `Join` node, `JoinType`, `how=` grammar
`shared/_constants/dataconst.py` (`QueryCONST`, `:134-171`): `HOW = "how"`, `JOINS = "joins"`.

`tools/query/_types.py`:
```python
class JoinType(BaseStrEnum):
    """How a relational :class:`~.Join` combines a frame with the table annotating it.
    ``inner`` keeps matched rows only; ``left`` keeps every frame row and fills unmatched table
    values with missing. ``outer``/``right`` are not members yet (a later version)."""
    INNER = "inner"
    LEFT = "left"
```
`tools/query/_expr.py`: `_ClauseT.JOIN = "join"` (add back; keep `LOGICAL`); new compact node after
`Logical`, before `Select`:
```python
class Join(Expr):
    """A relational join between the plan's frame and one annotating table.
    Args: table_name (None until the resolver binds it); left_on (key on the spatial frame: an index
    level or column); right_on (key in the table's obs); on (convenience input setting both when they
    share a name; not stored); region_key (table column restricting rows to the joined element when the
    table lists it, else None); how (JoinType, inner by default); kind ("join"). Composite keys are v2."""
    table_name: str | None = None
    left_on: str | None = None
    right_on: str | None = None
    region_key: str | None = None
    how: JoinType = JoinType.INNER
    kind: Literal[_ClauseT.JOIN] = _ClauseT.JOIN
    # model_validator(mode="before"): pop "on" -> fill left_on/right_on when they are None (conflict raises)
    # field_validator("how", mode="before"): None -> INNER, else JoinType(how)
    @property
    def is_bound(self) -> bool:
        return None not in (self.table_name, self.left_on, self.right_on)
```
`Select`: `joins: tuple[Join, ...] = ()`; `_ensure_tuple` covers `"joins"`; `MAX_JOINS: ClassVar[int] = 1`,
`JOIN_LIMIT_ERROR = "A plan carries at most %d join; got %d."`, after-validator raising `SidusValueError`;
`CONFIG_KEYS` unchanged (`how` is plan-level, not a column field input); `model_rebuild` adds `Join`.
`Expr.walk` already descends into `joins` (tuple of Expr).

`_parser.py`: `parse_inputs(..., how=None, left_on=None, right_on=None)` → `data["joins"] = (Join(how=how,
left_on=left_on, right_on=right_on),)` when any is given (user keys are an override the resolver keeps).
`_query.py`: `QUERY_KEYS += ("how", "left_on", "right_on")`; `_build_root` pops them and forwards; new
`Query.join -> Join | None` (`root.joins[0]` or None) and
`Query.with_join(join: Join | None = None, **changes) -> Self` (base = `join` or current join or `Join()`;
`Join.model_validate({**base.model_dump(), **changes})` so `how` strings revalidate; keeps `_source_token`
like `with_columns`). `Query.__bool__` unchanged → a how-only query is falsy and never attaches (document:
`how` must be given at the same precedence level as `column`/`where`; `_request_set.py:105-117`).
`dsl.py`: `join(table_name=None, on=None, left_on=None, right_on=None, region_key=None, how="inner") -> Join`;
`select(..., how=None, left_on=None, right_on=None)` and `query(...)` forward. NOT exposed to plotting style
kwargs or the `%{...}s` doc substitutions in v1 (Ben: front end later). `__init__.py`: export `Join`, `JoinType`, `join`. `_compiler.py`:
`compile_join(self, expr: Join)` default refuses ("a relational join is coordinated above the engines").
`backends/_anndata.py`: no code change; one docstring sentence on `compile_select` (`:826-836`): joins are
ignored here.

Edge cases: `Join(on="k")` → `left_on == right_on == "k"`; `Join(on="k", left_on="j")` → conflict raises;
`Query(how="left")` alone → falsy; `Select(joins=None)` → `()`; two joins → `ValidationError`;
`Query(root=..., how=...)` → `MIXED_INPUT_ERROR`; `how` inside a `Where` mapping raises (extra forbid).

Tests: `test__types.py::TestJoinType` (case-insensitive; unknown → `ValueError`); `test__expr.py::TestJoinNode`
(defaults/unbound, `how` from str/None, `is_bound`), `TestSelectJoins` (None → empty; one ok; two rejected
`match="at most 1 join"`), round-trip params gain `"join"`; `test__parser.py` (`parse_inputs(column="a",
how="left").joins == (Join(how="left"),)`; `how=None` → `()`); `test__query.py` (`Query(column="a",
how="left").join.how is JoinType.LEFT`; `QueryNormalizer({"column":"a","how":"left","bbox":(0,1,0,1)})`
routes `how`/`left_on`/`right_on` into the query; `with_join(table_name=, left_on=, right_on=)` binds/revalidates/
keeps token; how-only falsy);
`test_dsl.py` (forwarding only); `test__compiler.py` (`NullCompiler.compile_join`; dispatch node list adds
`Join()`); `backends/test__anndata.py` (a `Select` with an unbound `Join` executes identically).

Verify: as Stage 0 plus `uv run pytest tests/tools/elements -q`; `wc -l _expr.py` < 1000.

Hand-off: `JoinType.{INNER,LEFT}`; `Join(table_name, left_on, right_on, region_key, how)`+`is_bound`+`on`
convenience; `Select.joins` (≤1); `Query.join`, `Query.with_join`; `QUERY_KEYS` has `"how"`, `"left_on"`,
`"right_on"`; `parse_inputs(how=, left_on=, right_on=)`; `dsl.join`, `select(how=, left_on=, right_on=)`,
`query(how=)`; `BaseQueryCompiler.compile_join` refuses; engines ignore `Select.joins`.

## 5. Stage 2 — resolver binds the join (`table_name`, `on`, `region_key`)
`elements/_request_parsers.py` (CRLF): frozen dataclass next to `RegionTableMatchOrder`
`_TableJoinKeys(order: RegionTableMatchOrder | None, on: str | None, region_key: str | None)` (`on` = the
shared key name the rank found; becomes both `left_on` and `right_on` unless the user supplied them);
`_match_table(self, element, table_id) -> _TableJoinKeys` = single source of truth for what
`_check_region_table_keys` (`:334-372`) computes today plus `on`/`region_key`:
`on = instance_key if instance_key in data_keys else <the single shared name in sorted(set(data_index) &
set(table_keys))>` (more than one shared name and no usable instance_key → `NotImplementedError` "composite
join keys are not supported"); `region_key = region_key if (element_id in regions and region_key in
adata.obs.columns) else None`; `order` exactly today's ranking. `_check_region_table_keys` returns
`self._match_table(...).order` (ranking byte-identical). `_parse_queries` (`:455-464`): after
`with_columns(not_in_element, table_name=table_name)` do `keys = self._match_table(element, table_name)`;
`element.query = element.query.with_join(table_name=table_name, region_key=keys.region_key, left_on=<user
left_on or keys.on>, right_on=<user right_on or keys.on>)` (keeps a user `how`; user keys win and are
validated cheaply — `left_on` must be a frame index level/column name, `right_on` an obs column name — else a
clear `SidusValueError`; the table choice itself is untouched). Element-held-only branch: leave any unbound `Join(how=)` as is.
`_validate_table_name_consistency` (`:34-60`) also includes `queries.join.table_name` when set.

Edge cases: table lists the element but lacks the region column → `region_key=None`; INSTANCE-level match
(e.g. `dummy` for `test_shapes`) → `region_key=None`; `on` may be an obs *index* name for orders 2/5 —
recorded as is (Stage 4 guards it).

Tests (`tests/tools/elements/test__request_parsers.py::TestAnnotatedParser`): extend
`_annotated_parser_assertions` (`:290-315`) with expected `(join_table, join_left_on, join_right_on, join_region_key)`;
rows: `test_shapes`+`test_rna` → `("test_rna","cell_id","regions")`; `test_shapes`+`dummy` →
`("dummy","cell_id",None)`; index-key-only (`:386`) → `("test_2_rna","cell_id",None)`; element-held only →
no bound join; `test_user_how_survives_binding` (`column="total_counts", how="left"` → LEFT, bound);
`test_user_keys_override_the_inferred_key` (`left_on`/`right_on` given → kept; unknown names raise);
`test_validate_table_name_consistency_includes_the_join`; existing rows still pass.

Verify: `uv run pytest tests/tools/elements tests/tools/handlers/test__annotated.py tests/tools/query -q`;
ruff/pylint on the two files.

Hand-off: after `resolve_elements`, every shapes/points element with table-bound columns has
`element.query.join` bound (`table_name` == the columns' `table_name`; `left_on` present in the frame index or
columns, `right_on` in obs; `region_key` per the fuzzy rule; `how` user's or INNER). `_TableJoinKeys`/`_match_table` is the one
place computing keys.

## 6. Stage 3 — `SpatialFrameEngine` (pandas / GeoDataFrame / dask) + `Query.execute(sampleid=)`
New `tools/query/backends/_spatial_frame.py` (model on `_anndata.py`/`_base.py`):
`type SpatialFrame = pd.DataFrame | GeoDataFrame | dd.DataFrame`; `_SpatialFrameExpr(CompiledExpr)` (+`is_index`);
`_SpatialFrameSelector.resolve(frame, field) -> is_index` (raises `SpatialFrameLookUpError` when missing) and
`.read(frame, field, *, is_index)` (column → `frame[field]`; index level → pandas
`pd.Series(index.get_level_values(field), index=frame.index, name=field)`, dask `frame.index.to_series()`);
`_SpatialFrameOperatorEvaluator` (eq/ne/gt/lt/ge/le via `operator.*`, IN → `isin`, NOT_IN → `~isin`, BETWEEN →
`between`, BITWISE_AND/OR → `(s & v) != 0`/`(s | v) != 0`; `all_true(frame)`; result `.fillna(False).astype(bool)`
— NA → False like `_eval_pandas`); `_SpatialFrameLogicalEvaluator` (AND/OR via reduce, NOT via `~`);
`SpatialFrameCompiler(BaseQueryCompiler[_SpatialFrameExpr])` with `compile_column/alias/where/logical/select`
(`compile_agg` inherits `NotImplementedError`; `compile_select` refuses groupby with its own message; empty
plan → the frame; where-only → mask; columns-only → `frame.assign(**{label: series})[labels]`; both →
`frame[mask].assign(...)[labels]`; joins ignored); `SpatialFrameEngine(QueryEngine[SpatialFrame, _SpatialFrameExpr])` with
`select_masks(expr) -> bool Series | None`, `select_data(expr, mask=None) -> SpatialFrame` (`mask=` for protocol
parity only; removed in Stage 5), `on_sampleid` = no-op returning the Select, `compile`/`execute`.
Column resolution: `field` in columns → column; in `_get_index_name(frame)` → index level; else
`SpatialFrameLookUpError`; `id_column/layer_name/table_key/namespace/dtype` ignored (documented). `Where.value` may
be an `Expr` (pairwise Series comparison). Laziness: compile reads only `columns`, index names,
`isinstance(frame, dd.DataFrame)`; never `.compute()`, `len()`, `.head()`, `.to_numpy()`, `set_index`,
`repartition`, shuffle.
`logging/exceptions/_query.py` (+`__init__`): `SpatialFrameLookUpError(CompileError)`,
`MISSING_FIELD = "Field %r is neither a column nor an index level of the frame (columns: %s; index: %s)."`.
`_query.py`: `execute(self, table, axis="obs", sampleid: str | None = None)` → engine built, then
`engine.execute(engine.on_sampleid(self.root, sampleid))` (default keeps today's behavior).

Tests: new `tests/tools/query/backends/test__spatial_frame.py` — `TestSpatialFrameColumnResolution` (column, index level
pandas+dask, missing → `SpatialFrameLookUpError`, locator inputs ignored); `TestSpatialFrameWhereEvaluation` (operator
matrix with expected bool lists as raw params; NA → False; expression right side; dask computes equal to
pandas — compute only in the test); `TestSpatialFrameLogicalEvaluation`; `TestSpatialFrameSelect` (where-only mask aligned;
columns-only labeled/aliased, index preserved; both; empty plan → frame; agg/groupby → `NotImplementedError`;
GeoDataFrame geometry untouched; dask `npartitions` preserved); `TestSpatialFrameEngineSeam` (`on_sampleid` no-op;
laziness with the raising scheduler). `backends/test__base.py:15-27` parity test parametrized over
`AnnDataEngine` and `SpatialFrameEngine`. `test__query.py`: `execute(mock_adata, sampleid="test")` narrows like
`masks_from_query(sampleid=)`; unknown sample → unchanged.

Verify: `uv run pytest tests/tools/query -q && uv run pytest src/sidus/tools/query -q`; ruff/pylint on
`src/sidus/tools/query src/sidus/logging/exceptions tests/tools/query`.

Hand-off: `SpatialFrameEngine(frame).select_masks(select)` aligned to the frame (index / partitions);
`select_data(select)` → frame of labeled projections (empty plan → the frame); spatial-frame `Agg`/`groupby` raise
`NotImplementedError`; missing field → `SpatialFrameLookUpError`; `Query.execute(table, axis, sampleid)`.

## 7. Stage 4 — coordinator in `AnnotatedHandler` (shapes + lazy points)
`handlers/_annotated.py` (CRLF): delete `_query_anno_table_where`/`get_table_annotation` (`:51-114`); drop
the `TablesHandler`, `get_table_keys`, `awkward` imports; import `SpatialFrameEngine`, `Query`, `Select`, `Column`,
`Where`, `Logical`, `Alias`, `Join`, `JoinType`, `_get_index_name`.
Seams (v2-ready):
```python
@dataclass(frozen=True)
class _SplitPlan:
    table: Select | None      # table-side projections + AND-able table-only predicates
    spatial_frame: Select | None  # spatial-spatial-frame-side projections + AND-able spatial-frame-only predicates
    residual: Predicate | None  # subtrees mixing sides (v1 -> NotImplementedError; v2 -> mask algebra)
def _flatten_and(pred) -> tuple[Predicate, ...]         # recursive over Logical(AND)
def _sides(node, table_name) -> frozenset[str]           # {"table"} / {"spatial_frame"} / both, from Column.table_name
class AnnotatedHandler(DataHandlerBase):
    @classmethod
    def _split_plan(cls, select: Select, join: Join | None) -> _SplitPlan
    def _table_result(self, element, table_select: Select, join: Join) -> pd.DataFrame   # indexed by join.right_on; 0 cols when where-only
    def _spatial_frame_result(self, frame, spatial_frame_select: Select | None) -> frame               # rows restricted, aliases materialized, attrs kept
    def _merge(self, frame, table_result: pd.DataFrame, join: Join, *, restrict: bool) -> frame
    def get_annotated_table(self, element_id, bbox=None, scope=None) -> frame            # signature unchanged
```
`_split_plan`: `groupby` → `NotImplementedError`; projections partitioned by `_sides` (`{"table"}` → table;
`{"spatial_frame"}`/empty → frame; both → `NotImplementedError` "cross-side projection"); each operand of
`_flatten_and(select.where)` routed by side, mixed → `residual`; sub-plans via `Logical.safe_join`;
table parts without a bound join → `SidusValueError`.
`_table_result`: `table = self.sdata[join.table_name]`; guard `join.right_on in table.obs.columns` else
`NotImplementedError` (engine labels via `obs[on]`, `_anndata.py:659-661`); restrictions =
`[table_select.where] + [Where(column=Column(field=join.region_key, table_name=join.table_name),
value=element.element_id)] if join.region_key`; projections = `table_select.column or (Column(field=join.right_on,
table_name=join.table_name),)`; `plan = Select(column=projections, where=Logical.safe_join(restrictions))`;
stamp `instance_key=join.right_on` on all projection columns via `Query(plan).with_columns(...)`;
`result = query.execute(table, sampleid=element.sampleid)`; Series → `to_frame()`; require a `pd.DataFrame`
indexed by `join.right_on` else `NotImplementedError` (scalar reductions / ragged outputs not joinable in v1);
`CategoricalIndex` → `pd.Index(idx.astype(idx.categories.dtype), name=idx.name)`; drop NA keys; non-unique
index → `SidusValueError` (tentative — see Risk 6; many FRAME rows per key value are normal and all kept);
drop a projected column named `join.right_on`.
`_spatial_frame_result`: `mask = SpatialFrameEngine(frame).select_masks(spatial_frame_select)`; `out = frame if mask is None else
frame[mask]`; aliases → `SpatialFrameEngine(out).select_data(Select(column=aliases))` and `out.assign(...)` for
labels not already columns (lazy; attrs preserved by selection/assign).
`_merge`: key = index level (`get_level_values` / `ddf.index.to_series()`) if `join.left_on in
_get_index_name(frame)` else `frame[join.left_on]`; zero-column table result → `frame[key.isin(table_result.index
.to_numpy())]`; else `how = INNER if restrict else join.how`; drop frame columns colliding with table labels
(never the key); pandas: `left.merge(table_result, left_index=True | left_on=join.left_on, right_index=True,
how=how)` (frame's own method so a GeoDataFrame stays one; `left_on`+`right_index` keeps the left index so
`_reset_index` behaves as today); dask: `dd.merge(left, table_result, left_on=.. | left_index=True,
right_index=True, how=how)` (broadcast; no `set_index`/shuffle); restore attrs.
`get_annotated_table`: bbox filter (unchanged) → `if not element.query: return` → split → residual →
`NotImplementedError("predicates mixing frame and table columns under OR/NOT are not supported yet;
combine with AND or split the query")` → frame result → table result → merge (`restrict=split.table.where
is not None`: only USER table predicates force inner semantics; region/sample restrictions are pre-join
conditions) → `_reset_index`.
`PointsHandler.get_points_tables` (`:234-243`): drop the `len(index)` sort; iterate resolver order.
`ShapesHandler.get_shapes` keeps its size sort (pandas).

Edge cases: empty query; frame where-only; frame projection-only (aliases); table where-only (key
restriction, no columns; also under left); table projection-only inner/left; both with `restrict`; alias
labels from the table; ragged table predicate reduced with `agg` works; bare ragged table predicate →
engine `CompileError.RAGGED_FILTER` (explicit `agg` required — see Risk 1); region-less table; table listing
two regions with repeated ids (region restriction selects the element's rows); loose sample restriction;
frame key in index (shapes) vs column (points; also `sdata["test_shapes"].reset_index()` registered as a
pandas column-key case); categorical table key vs int/str frame key; dask laziness; attrs preserved; column
collision (table wins); scalar table reduction → `NotImplementedError`.

Tests (`tests/tools/handlers/test__annotated.py`, CRLF; keep the existing 8): build the points table inline
from the factories (module-level helper ok if reused >2×): `ids = sorted(sdata["test_points"]["instance_id"]
.unique().compute().tolist()); sdata["test_points_table"] = create_anndata(AnnDataConfig(sampleid="test",
dtype="rna", regions="test_points", instance_key="instance_id", instance_ids=ids, n_cells=len(ids),
obs_cols={"point_score": [float(i) for i in ids]}))`. Laziness: `with dask.config.set(scheduler=_forbid):
out = handler.get_points_tables()`, compute afterwards; pass an explicit `bbox` so bounds aren't computed.
`TestSplitPlan` (pure; raw-grammar params → expected table/frame field lists; `or` mixing → residual;
cross-side projection/groupby → `NotImplementedError`). `TestShapesJoin`: mixed projection (4 rows, both
columns); logical where on frame columns; left keeps unmatched rows (8 rows, NaN); table predicate restricts
under left; frame predicate + left projection; where-only table restricts without adding columns; alias
label (prebuilt `alias(col("total_counts"), "tc")` as `column=`); mixed OR raises; region restriction picks
the element's rows (table with regions `["test_shapes","dummy_shapes"]` sharing ids via `anndata.concat`);
loose sample restriction (`_mock_sdata(with_attrs=False)`); reduced ragged predicate joins
(`_mock_sdata(include_awkward=True)`, prebuilt `agg(where("awk:a", 5, ">"), "any")`); bare ragged raises;
key in a frame column; output keeps transform attrs; duplicate table keys raise. `TestPointsJoin`: project a
table column lazily (npartitions unchanged, attrs kept, values right after compute, categorical→int key);
table predicate restricts rows; `get_points_tables` never computes. Facade/engine behavior is not re-asserted
here (Stages 1–3 own it).

Verify: `uv run pytest tests/tools/handlers tests/tools/elements tests/tools/query -q`; `uv run pytest
tests/plotting -q`; `uv run pytest tests -q -m "not slow"`; ruff/pylint on `_annotated.py` and its test.

Hand-off: `get_shapes()`/`get_points_tables()` contract unchanged; join path engine-based; `_annotated.py`
no longer imports `TablesHandler`; the `mask=` branch has no callers; `_split_plan/_table_result/
_spatial_frame_result/_merge` are the v2 extension points.

## 8. Stage 5 — cleanup, docs, follow-ups
Remove `mask=` from `QueryEngine.select_data` (`_base.py:59-62`), `AnnDataEngine.select_data`
(`_anndata.py:918-957`, incl. the hold-over comment), `SpatialFrameEngine.select_data`, `Query.data_from_query`
(`_query.py:409-445`), `TablesHandler.get_data` (`_tables.py:245-289`); delete
`test__query.py::test_a_supplied_mask_narrows_the_selection` (`:247-251`) and
`test__anndata.py::test_a_mask_narrows_a_whole_layer_read_along_the_join_axis` (`:789-800`); re-check
`test__base.py` parity. Docs: `_annotated.py` module/class docstrings describe the coordinator; `%{how}s`
substitution in `shared/_docs/_substitutions.py:161-178` and `how` documented on `resolve_elements` /
`ElementResolver.from_inputs` / `build_element_requests`; `AGENTS.md` "Query" line adds `backends/_spatial_frame.py`
and the coordinator; `.claude/memories/query-module-map.md` (Logical/Join/JoinType, SpatialFrameEngine,
coordinator, consumers) and `query-docs-tests-conventions.md` (new baselines, `test__spatial_frame.py` home);
`cd docs && make html` (nitpicky) and fix cross-refs. Backlog to record: `Query` engine dispatch by data
type / public `engine=` injection; share `refuse_groupby` between backends; `get_points_tables` ordering
policy; NA-semantics parity audit between `_eval_pandas` and the frame evaluator; `tools/spatial.py:39`
stale `shapes_element_id=` kwarg; `_cluster_metrics.py:140` `get_data(adata, ...)` AnnData-positional path;
`_shapes_render.py:520` full-column `compute()` per render.
Verify: `uv run pytest tests -q`, `uv run pytest src/sidus -q`, `uv run ruff check src tests`,
`uv run pylint src/`, `uv run black src/sidus --check`, `uv run flake8 .`, docs build.

## 9. v2 backlog (not in scope)
Coordinator mask algebra (table-only subtrees → key-labeled masks, spatial-frame-only → frame masks; `& | ~` after
alignment, unmatched → False, semantics per `how`); spatial joins (`Join` predicate on geometry,
aggregations); composite/pair keys; `outer`/`right`; join chaining (`Select.joins` > 1); frame
`Agg`/`groupby`; spatial-frame `on_sampleid`.

## 10. Risks / decisions for Ben (my recommendation in bold)
1. **DECIDED (Ben 2026-08-18): a bare ragged table predicate raises (engine `RAGGED_FILTER`); users must write
   `agg="any"/"all"`.** (Today `_annotated.py:93-95` reduced with an implicit `ak.any`; nothing relies on it.)
2. `on` must be an obs column for the unchanged engine to label output; match orders 2/5 can yield an obs
   *index* name → **v1 raises `NotImplementedError` in the coordinator** (not reachable with the fixtures).
3. `merge` drops `.attrs` (transforms) → **Stage 4 restores them** (plotting depends on it).
4. **DECIDED (Ben 2026-08-18): SQL reading — region/sample restrictions are pre-join (ON) conditions, so
   unmatched geometries survive under `left`; a USER table predicate is post-join and drops them.** Ben also
   requires user-specifiable `left_on`/`right_on` in the IR (done in Stage 1; not exposed to plotting yet).
5. Sample restriction is new: **Stage 4 passes `element.sampleid` through loose `on_sampleid`.**
6. Duplicate TABLE rows per join-key value (tentative — Ben to revisit after reading): SpatialData lets one
   table annotate several regions (`region=["A_cells","A_nuclei"]`, rows told apart by the region column;
   `instance_key` unique only within a region). Nothing about the facade changes — one frame per pass, the
   frame drives resolution. If the table lists the element, the region restriction makes keys unique. If it
   was matched by instance key only (no region restriction possible), obs may hold two rows for `cell_id=1`
   and a merge would multiply that geometry → **v1 raises `SidusValueError`** (alternatives: keep first, or
   allow SQL duplication). Many FRAME rows per key (points per cell, split multipolygons with one label) are
   normal and are all kept — that direction is not the issue.
7. **DECIDED (Ben 2026-08-18): `get_points_tables` iterates resolver order** (shapes keep the size sort).
8. `how` precedence: `how` at a lower precedence level than `column`/`where` is shadowed; a how-only query is
   falsy and never attaches (**document**).
9. `outer`/`right` **not declared as members** (clean `ValueError`), not accepted-then-refused.
10. Line budgets: `_expr.py` 924 / `_anndata.py` 972 vs pylint 1000 — **keep the `Join` node compact; Stage 5's
    `mask=` removal gives `_anndata.py` headroom.**
11. **DECIDED (Ben 2026-08-18): Stage 0 keeps `Logical.safe_join` as the method name.**

## 11. Hand-off log (append per stage: date, agent, commit, what changed, surprises, next)
_(empty)_
