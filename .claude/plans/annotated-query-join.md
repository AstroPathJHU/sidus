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
`tools/query/**` and `tests/tools/query/**` are mostly LF, BUT `query/__init__.py`, `query/_parser.py`,
`query/dsl.py`, and `tests/tools/query/test_dsl.py` are CRLF (verified at HEAD 2026-08-20) — preserve
each file's existing endings and check `git diff --stat` for whole-file blowups after edits.
Invoke `sidus-python-conventions` (src),
`sidus-pytest-conventions` (tests), `sidus-documentation` (docstrings) before editing. Ben's test rulings
(`.claude/memories/query-docs-tests-conventions.md`): no IR-node construction/lambdas inside `pytest.param`
(raw grammar dicts/lists fine); one-line test docstrings; each behavior asserted once at the layer that owns
it; entry points test only what they add. Lint: `uv run ruff check`, `uv run pylint` (`too-many-lines`=1000;
`_expr.py` is 924 lines, `backends/_anndata.py` 972 — add nothing bulky, never add a disable). Sphinx is
nitpicky with autoapi: every `:class:`~.X`` must resolve. Baseline: `uv run pytest tests/tools/query
tests/tools/handlers/test__annotated.py tests/tools/elements/test__request_parsers.py -q` → 381 passed
(re-verified 2026-08-20; `tests/tools/query` alone is 334, not the 340 in pre-commit notes).
Ben reviews each stage's diff before commit (never commit unprompted); one stage = one branch/commit.

**Fixed contracts (do not change).**
- Element/table selection: `_AnnotationParser._parse_queries` (`elements/_request_parsers.py:434-467`),
  `_split_direct_element_matches` (`:415-432`), `_get_annotation_target_from_tables` (`:374-413`),
  `RegionTableMatchOrder` (`:298-306`), `_check_region_table_keys` (`:334-372`),
  `ElementCandidate.is_table_valid` (`elements/_request_set.py:85-103`).
- Engine seam: `query/backends/_base.py:35-76` (labeled containers; cross-engine joins live above engines).
  A relational `Join` is coordinator-only: direct execution of any `Select` carrying relational `joins` must fail loudly;
  engines receive only join-free sub-plans. AnnData projection labeling by `Column.instance_key`:
  `_SelectEvaluator._index/_project_single_column/project` (`backends/_anndata.py:652-719`); `on_sampleid` is
  loose (`:887-905`). AnnData engine behavior otherwise unchanged.
- Handler entry points/output: `ShapesHandler.get_shapes()` (`_annotated.py:170-178`; callers
  `plotting/_spatial/_spatial_layers.py:126`, `tools/spatial.py:42`) and `PointsHandler.get_points_tables()`
  (`:234-243`; caller `_spatial_layers.py:158`) return `dict[element_id -> GeoDataFrame | dd.DataFrame]`
  with projected labels as columns and index reset by `_reset_index` (`:32-36`).

**Verified facts shaping the design.**
1. `AnnDataEngine.execute(Select(column=(Column(f, instance_key="cell_id"),), where=...))` → `pd.Series`
   indexed by `obs["cell_id"]`; two columns → `pd.DataFrame`; where-only → positional `np.ndarray`. Index is a
   `CategoricalIndex` when the obs key is categorical (fixtures) → drop NA keys first, then cast to
   `idx.categories.dtype` before merge.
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
7. Scale assumption: the SpatialFrame may be arbitrarily large/lazy (including ≥100M dask rows), but the
   annotation-table projection returned by the AnnData engine is an in-memory pandas object and is expected
   to fit in memory; the dask path broadcasts that small right-hand result to the spatial partitions.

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
   removable after the feature is complete, but removal is a separate optional API-cleanup stage (Stage 6).
8. IR: rename the logical combinator `Join` → `Logical` (Stage 0); new relational `Join` pydantic `Expr`
   node (`table_name`, `on`, `region_key`, `how: JoinType`) on `Select.joins: tuple[Join, ...]` (≤1 in v1);
   parser stores an unbound `Join(how=)`; resolver completes it; the coordinator stamps
   `Column.instance_key=join.right_on` on the table sub-plan (engine unchanged). `Column.table_name` stays the
   per-column qualifier.
9. Coordinator lives in `_annotated.py`; caller-facing output contract unchanged.
10. Multi-session/multi-agent staged plan; hand-off notes per stage; spatial joins/aggregations are v2
    backlog (the `Join` node is the seam) — out of scope if hard.
11. Relational joins are never silently ignored. A joined `Select` executed directly on an engine raises; the
    coordinator is responsible for splitting the resolved plan and constructing join-free engine sub-plans.
12. Resolver candidate ranking/table selection is unchanged by join-key inference. Ambiguous/composite join
    keys may fail only after the winning annotation table has been selected.

## 2. Stage map

| Stage | Goal | Main files | Needs | Hand-off |
|---|---|---|---|---|
| 0 | Rename logical `Join` → `Logical` | `tools/query/*`, tests, `.claude/memories/query-module-map.md` | — | `Logical`, `_ClauseT.LOGICAL`, `dsl.logical`, `compile_logical`; names `Join/join/compile_join` free |
| 1 | Relational `Join`, `JoinType`, `how=` grammar, `Select.joins`, `Query.join/with_join`, dsl `join` | `_types.py`, `_expr.py`, `_parser.py`, `_query.py`, `dsl.py`, `_compiler.py`, `dataconst.py`, tests | 0 | IR + facade surface for joins; compliation of joined plans fails loudly |
| 2 | Resolver binds `Join(table_name, on, region_key)` for any table-side reference | `elements/_request_parsers.py`, tests | 1 | winning table selected exactly as today; bound join whenever any query expression references that table |
| 3 | `SpatialFrameEngine`/`SpatialFrameCompiler` (pandas/GeoDataFrame/dask, lazy); `Query.execute(sampleid=)` | `backends/_spatial_frame.py`, `exceptions/_query.py`, `_query.py`, tests | 0,1 | spatial-frame masks/projections with AnnData semantic parity; joined plans rejected |
| 4A | Coordinator plan splitting + table execution + shapes/GeoDataFrame join | `handlers/_annotated.py`, tests | 1,2,3 | join-free sub-plans, safe key normalization/collision handling, shapes path live |
| 4B | Lazy points/dask broadcast join + sort fix | `handlers/_annotated.py`, tests | 4A | points↔table path live without computing the SpatialFrame; resolver order preserved |
| 5 | Docs, feature cleanup, full validation, backlog | docs/docstrings, AGENTS.md, memories | 4B | documented/validated feature surface; `mask=` still compatible |
| 6 | Optional `mask=` API cleanup after compatibility check | query backends/facade, `_tables.py`, tests | 5 | remove/deprecate only if compatibility policy allows; not required by join feature |

Per stage: tests green → ruff/pylint clean on touched files → hand-off note appended to §13 of the repo
copy → Ben reviews → commit.
## 3. Stage 0 — rename the logical combinator `Join` → `Logical`
Pure rename + doc/cross-ref sweep; behavior identical for in-memory use. Acknowledged wire-format
change: the serialized `kind` discriminator for logical nodes goes `"join"` → `"logical"`, and Stage 1
re-uses `"join"` for the relational node, so an externally persisted or user-written
`{"kind": "join", ...}` mapping changes meaning across the two stages (accepted pre-1.0; nothing in
the repo persists serialized plans).

`tools/query/_expr.py`: `_ClauseT.JOIN="join"` (`:64`) → `LOGICAL="logical"` (Stage 1 re-adds `JOIN`);
fix the `_ClauseT` docstring (`:51-57`), which wrongly names `_SelectClauseT` (pre-existing copy-paste);
`walk_filtered` annotation (`:131`); `PredicateExpression.__and__/__or__/__invert__` (`:432-442`) build
`Logical`; `class Join(PredicateExpression)` (`:671`) → `class Logical`, `kind: Literal[_ClauseT.LOGICAL]`,
`_normalize_join` → `_normalize_operator`; keep the method name `safe_join` and its doctests (`Logical.safe_join`)
— option: rename to `Logical.combine` if Ben prefers, callers are only `Select._normalize_clause` (`:869-870`),
`_parser.py:102,132,134,168`, `_query.py:397`; unions (`:912-921`) `Predicate = Where | Logical | Agg`,
`Expression = Column | Alias | Where | Logical | Agg`; `model_rebuild` tuple (`:923`).
`_types.py` docstrings (`:19` "a boolean join" → "a boolean logical operation", `:62,67`); `_parser.py` import (`:27`), `safe_join` sites, docstrings (`:8,124`);
`_query.py` import (`:36`), `_clause_labels` (`:197`), `walk_query` annotation (`:259`), `masks_from_query`
(`:397`), docstrings ("a logical node flattens"); `_compiler.py` import (`:23`), `compile_join` (`:176-182`) →
`compile_logical(self, expr: Logical)`; `backends/_anndata.py` import (`:30`), `compile_join` (`:771`) →
`compile_logical` (keep "join axis" wording — it names the key axis); `dsl.py` `join()` (`:168-187`) →
`logical(operands, operator=LogicalOperator.AND)`, `and_/or_/not_` return `Logical`; `__init__.py` exports
`Logical`/`logical` (drop `Join`/`join`), module docstring (`:4`); `.claude/memories/query-module-map.md`.
Sweep (two passes; the grep is a completion check, not the work list):
(1) `grep -rn -E "\bJoin\b|compile_join|\bjoin\(|['\"]join['\"]" src/sidus/tools/query tests/tools/query`
→ zero hits apart from Python `str.join` method calls (`.` is a word boundary, so `", ".join(` matches;
known benign hit: `_query.py:358`) — also catches the `"join"` string literals the old regex missed (kind params at
`test__expr.py:527,537`, `test__compiler.py:176`, the `test_dsl.py:109` sentinel, `__all__` entries) and
bare `join` imports fail collection anyway; `safe_join` deliberately does not match.
(2) `grep -rn -E "\bjoin\b" src/sidus/tools/query tests/tools/query` → remaining hits reviewed by eye:
only kept prose may survive ("join axis" wording in `backends/`, "OR-joins"/"AND-joins" verb docstrings).
Then `uv run pytest tests/tools/query --collect-only -q` proves imports resolve.

Tests (rename only): `tests/tools/query/test__expr.py` (`:22,42,332-336,373,483,527-537` — expected names
"Logical"/"logical", `TestJoinConstruction` → `TestLogicalConstruction`, `TestSafeJoin` keeps its name),
`test__types.py:40` ("a boolean join" → "a boolean logical operation"), `test__parser.py:19,126,141`,
`test__query.py:12,184`, `test__compiler.py:16,50-53,176`, `test_dsl.py:5,7,
47-80,109`, `backends/test__anndata.py:562` (`TestJoinEvaluation` → `TestLogicalEvaluation`; docstrings at
`:516-519,581,617-622` say "logical").

Verify: `uv run pytest tests/tools/query -q` (334 passed, unchanged — 340 in older notes is stale; six
tests were consolidated before the §6 pass was committed); `uv run pytest src/sidus/tools/query -q`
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
`compile_join(self, expr: Join)` refuses ("a relational join is coordinated above the engines"); add a small
shared `refuse_joins(select)`/equivalent guard used by `compile_select` so a `Join` cannot sit on `Select.joins`
without being dispatched. `backends/_anndata.py`: `compile_select` calls that guard before normal evaluation;
otherwise no behavior change. The coordinator later constructs new `Select(..., joins=())` sub-plans before
calling any engine.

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
`Join()`; a `Select` carrying `joins` is refused); `backends/test__anndata.py` (a `Select` with an unbound or
bound relational `Join` raises rather than executing as if the join were absent).

Verify: as Stage 0 plus `uv run pytest tests/tools/elements -q`; `wc -l _expr.py` < 1000.

Hand-off: `JoinType.{INNER,LEFT}`; `Join(table_name, left_on, right_on, region_key, how)`+`is_bound`+`on`
convenience; `Select.joins` (≤1); `Query.join`, `Query.with_join`; `QUERY_KEYS` has `"how"`, `"left_on"`,
`"right_on"`; `parse_inputs(how=, left_on=, right_on=)`; `dsl.join`, `select(how=, left_on=, right_on=)`,
`query(how=)`; `BaseQueryCompiler.compile_join`/the `compile_select` join guard refuse relational joins;
compilation must raise and never ignore `Select.joins`.

## 5. Stage 2 — resolver binds the join (`table_name`, `on`, `region_key`)
`elements/_request_parsers.py` (CRLF): 

Keep `_check_region_table_keys` (`:334-372`) responsible for `RegionTableMatchOrder` ranking. The left
and right join keys are the left and right `instance_keys` in ElementRequest.

`_parse_queries` (`:434-467`): annotation attachment must not depend on table-backed *projections* existing.
After the resolver has bound `Column.table_name` for expressions not held by the spatial element, determine
whether **any `Column` anywhere in the query expression tree** references the winning `table_name` (projection,
alias input, `Where`, nested `Logical`, or `Agg` used by a predicate). If so, infer keys and bind the join:
`element.query = element.query.with_join(table_name=table_name, region_key=keys.region_key,
left_on=<user left_on or keys.on>, right_on=<user right_on or keys.on>)`. User `how` survives; user keys win
and are validated cheaply — `left_on` must be a frame index level/column name, `right_on` an obs column name
— else a clear `SidusValueError`. Element-held-only queries leave an optional unbound `Join(how=)` as is.
`_validate_table_name_consistency` (`:34-60`) also includes `queries.join.table_name` when set.

Edge cases: table lists the element but lacks the region column → `region_key=None`; INSTANCE-level match
(e.g. `dummy` for `test_shapes`) → `region_key=None`; `on` may be an obs *index* name for orders 2/5 —
recorded as is (Stage 4A guards it after the table wins).

Tests (`tests/tools/elements/test__request_parsers.py::TestAnnotatedParser`): extend
`_annotated_parser_assertions` (`:290-315`) with expected `(join_table, join_left_on, join_right_on,
join_region_key)`; rows: `test_shapes`+`test_rna` → `("test_rna","cell_id","regions")`;
`test_shapes`+`dummy` → `("dummy","cell_id",None)`; index-key-only (`:386`) →
`("test_2_rna","cell_id",None)`; element-held only → no bound join;
`test_user_how_survives_binding` (`column="total_counts", how="left"` → LEFT, bound);
`test_user_keys_override_the_inferred_key` (`left_on`/`right_on` given → kept; unknown names raise);
`test_table_only_where_binds_join` (no table projection); `test_frame_projection_table_where_binds_join`
(mixed plan); `test_join_key_ambiguity_does_not_change_table_ranking` (ranking completes/selects the same table,
then key binding raises if the winner needs an unsupported composite key);
`test_validate_table_name_consistency_includes_the_join`; existing ranking rows still pass unchanged.

Verify: `uv run pytest tests/tools/elements tests/tools/handlers/test__annotated.py tests/tools/query -q`;
ruff/pylint on the two files.

Hand-off: after `resolve_elements`, every shapes/points element whose query contains any table-bound
`Column` has `element.query.join` bound (`table_name` is the selected annotating table; `left_on` present in
the frame index or columns, `right_on` in obs; `region_key` per the fuzzy rule; `how` user's or INNER).
`_check_region_table_keys` owns ranking only; `_infer_table_join_keys` owns join-key inference only.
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
(`compile_agg` inherits `NotImplementedError`; `compile_select` refuses groupby with its own message; empty plan → the frame; where-only → mask; columns-only →
`frame.assign(**{label: series})[labels]`; both → `frame[mask].assign(...)[labels]`).
`SpatialFrameEngine(QueryEngine[SpatialFrame, _SpatialFrameExpr])` has `select_masks(expr) -> bool Series | None`,
`select_data(expr, mask=None) -> SpatialFrame` (`mask=` remains for protocol/API parity through Stage 5),

Column resolution: `field` in columns → column; in `_get_index_name(frame)` → index level; else
`SpatialFrameLookUpError`; `id_column/layer_name/table_key/namespace/dtype` ignored (documented). `Where.value`
may be an `Expr` (pairwise Series comparison). Laziness: compile reads only `columns`, index names,
`isinstance(frame, dd.DataFrame)`; never `.compute()`, `len()`, `.head()`, `.to_numpy()`, `set_index`,
`repartition`, shuffle. A relational `Join` reaching this engine raises a compile error, when passed.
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
## 7. Stage 4A — coordinator + shapes/GeoDataFrame path
`handlers/_annotated.py` (CRLF): delete `_query_anno_table_where`/`get_table_annotation` (`:51-114`); drop
the `TablesHandler`, `get_table_keys`, `awkward` imports; import `SpatialFrameEngine`, `Query`, `Select`, `Column`,
`Where`, `Logical`, `Alias`, `Join`, `JoinType`, `_get_index_name`.

Seams (v2-ready):
```python
@dataclass(frozen=True)
class _SplitPlan:
    table: Select | None  # join-free table projections + AND-able table-only predicates
    spatial_frame: (
        Select | None
    )  # join-free frame projections + AND-able frame-only predicates
    residual: (
        Predicate | None
    )  # mixed-side subtree (v1 -> NotImplementedError; v2 -> mask algebra)


def _flatten_and(pred) -> tuple[Predicate, ...]: ...
def _sides(node, table_name) -> frozenset[str]: ...
def _restore_attrs(source, out): ...
def _normalize_table_join_index(result: pd.DataFrame, join: Join) -> pd.DataFrame: ...
def _check_projection_collisions(frame, labels, join: Join) -> None: ...


class AnnotatedHandler(DataHandlerBase):
    @classmethod
    def _split_plan(cls, select: Select, join: Join | None) -> _SplitPlan: ...
    def _table_result(self, element, table_select: Select, join: Join) -> pd.DataFrame: ...
    def _spatial_frame_result(self, frame, spatial_frame_select: Select | None): ...
    def _merge(self, frame, table_result: pd.DataFrame, join: Join, *, restrict: bool): ...
    def get_annotated_table(self, element_id, bbox=None, scope=None): ...
```

**Coordinator invariant:** the resolved top-level `Select` may carry the relational `Join`; every sub-plan
sent to `AnnDataEngine` or `SpatialFrameEngine` must be reconstructed with `joins=()`. Add explicit assertions
(or equivalent construction helpers) in `_split_plan`/execution so this cannot regress. Engine tests in Stages
1/3 guarantee a leaked joined sub-plan fails loudly.

`_split_plan`: `groupby` → `NotImplementedError`; projections partitioned by `_sides` (`{"table"}` → table;
`{"spatial_frame"}`/empty → frame; both → `NotImplementedError` "cross-side projection"); each operand of
`_flatten_and(select.where)` routed by side, mixed → `residual`; sub-plans via `Logical.safe_join`, always
`Select(..., joins=())`. Table parts without a bound join → `SidusValueError`. Assert both returned sub-plans
have empty `.joins`.

`_table_result`: `table = self.sdata[join.table_name]`; guard `join.right_on in table.obs.columns` else
`NotImplementedError` (engine labels via `obs[on]`, `_anndata.py:659-661`; match orders resolving only to an
obs index remain unsupported in v1). Restrictions = `[table_select.where] + [Where(column=Column(field=
join.region_key, table_name=join.table_name), value=element.element_id)] if join.region_key`; projections =
`table_select.column or (Column(field=join.right_on, table_name=join.table_name),)`; build a **join-free**
`Select(column=projections, where=Logical.safe_join(restrictions), joins=())`; stamp
`instance_key=join.right_on` on all projection columns via `Query(plan).with_columns(...)`;
`result = query.execute(table, sampleid=element.sampleid)`; Series → `to_frame()`; require a `pd.DataFrame`
indexed by `join.right_on` else `NotImplementedError` (scalar reductions / ragged outputs not joinable in v1).
Normalize in `_normalize_table_join_index`: drop NA index values first; if the remaining index is a
`CategoricalIndex`, cast it to `idx.categories.dtype`; preserve/index-name-check `join.right_on`; then reject
non-unique table keys with `SidusValueError` (see Risk 6). Drop a projected column named `join.right_on`.

`_spatial_frame_result`: evaluate only the join-free frame sub-plan.
`mask = SpatialFrameEngine(frame).select_masks(spatial_frame_select)`; `out = frame if mask is None else frame[mask]`; aliases/projections are
materialized lazily through a join-free `Select`. Do **not** silently skip a requested output label because it
already exists on the frame.

**Collision policy:** annotation outputs may not overwrite existing SpatialFrame columns. Before assignment/
merge, `_check_projection_collisions` raises a clear `SidusValueError` for any requested annotation label that
collides with an existing frame column (rather than "table wins"). The join key is not a projected replacement;
protect the active GeoDataFrame geometry column and point coordinate/key columns naturally through the same
rule. Frame-side aliases that target an already-existing label also raise rather than being silently skipped.
Users must choose an explicit non-conflicting alias.

`_merge` in Stage 4A implements pandas/GeoDataFrame only: key = index level when `join.left_on in
_get_index_name(frame)` else `frame[join.left_on]`; zero-column table result → membership filter; otherwise
`how = INNER if restrict else join.how` and `left.merge(..., right_index=True, how=how, sort=False)`. Use the
frame's own merge so a GeoDataFrame stays one. Preserve left-frame ordering for `inner`/`left` and lock it with
tests; if pandas' merge behavior does not guarantee the required ordering for the exact key/index case, use a
small temporary positional column internally and remove it afterward. Call `_restore_attrs(frame, out)` after
every merge (`out.attrs = dict(frame.attrs)` for pandas/GeoDataFrame semantics; Stage 4B extends the helper for
dask). Boolean row selection already preserves attrs.

`get_annotated_table`: bbox filter (unchanged) → `if not element.query: return` → split → residual →
`NotImplementedError("predicates mixing frame and table columns under OR/NOT are not supported yet; combine
with AND or split the query")` → frame result → table result → merge (`restrict=split.table.where is not None`:
only USER table predicates force inner semantics; region/sample restrictions are pre-join conditions) →
`_reset_index`. `ShapesHandler.get_shapes` keeps its current pandas size sort.

Edge cases for this stage: empty query; frame where-only; frame projection-only/aliases; table where-only
(key restriction, no added columns; also under left); table projection-only inner/left; both with `restrict`;
annotation alias; ragged table predicate reduced with `agg`; bare ragged → `CompileError.RAGGED_FILTER`;
region-less table; table listing two regions with repeated ids (region restriction selects this element);
loose sample restriction; frame key in index and a pandas frame key in a column; categorical table key;
NA table join keys; attrs preserved; conflicting annotation/frame label raises; scalar table reduction →
`NotImplementedError`.

Tests (`tests/tools/handlers/test__annotated.py`, CRLF; keep existing tests): `TestSplitPlan` (raw-grammar
params → expected table/frame field lists; both returned plans have `joins == ()`; mixed OR → residual;
cross-side projection/groupby → `NotImplementedError`). `TestShapesJoin`: mixed projection; logical frame
where; left keeps unmatched rows with NA annotation; table predicate restricts under left; frame predicate +
left projection; where-only table restricts without adding columns; alias label; mixed OR raises; region
restriction; loose sample restriction; reduced ragged predicate joins; bare ragged raises; key in frame column;
NA/categorical join-key normalization; output keeps transform attrs; duplicate table keys raise; conflicting
annotation label/geometry/other existing frame label raises; `inner` and `left` preserve expected left row order.
Add a direct coordinator invariant test showing its table/frame sub-plans are join-free; do not re-test engine
refusal here (Stages 1/3 own that).

Verify: `uv run pytest tests/tools/handlers tests/tools/elements tests/tools/query -q`; `uv run pytest
tests/plotting/_spatial -q`; ruff/pylint on `_annotated.py` and its test.

Hand-off: shapes/GeoDataFrame joins are live; `_split_plan` produces only join-free engine plans;
`_normalize_table_join_index`, `_restore_attrs`, and collision checks centralize relational safety;
`TablesHandler` is no longer used by `_annotated.py` for the shapes path. Points/dask remains Stage 4B.

## 8. Stage 4B — lazy points/dask broadcast join + sort fix
Extend the Stage 4A coordinator to dask points without changing its plan semantics. The SpatialFrame side may
contain ≥100M rows and must remain lazy throughout handler construction/resolution and query graph building.
The right-hand AnnData projection is intentionally an in-memory `pd.DataFrame` expected to fit in memory and
is broadcast to each dask partition; v1 does not support an independently huge/lazy annotation table.

`_merge`: add the dask branch. For key-in-index use `frame.index.to_series()` for membership and
`left_index=True`; otherwise use `left_on=join.left_on`; table result stays `right_index=True`.
`dd.merge(left, table_result, ..., how=how)` must remain the blockwise broadcast path: no `set_index`, shuffle,
`repartition`, `compute`, `head`, `len`, or conversion of the left frame. Keep `npartitions`. Extend
`_restore_attrs` with `out.attrs.update(frame.attrs)` for SpatialData dask objects (direct attrs assignment
raises on its accessor). Zero-column table results use the dask-safe Series/index membership route, never
`dd.Index.isin`.

`PointsHandler.get_points_tables` (`:234-243`): remove the `len(index)` size sort and iterate resolver order
(Decision 7). Do not promise a new global row-order contract for dask; preserve partitioning and values.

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

Hand-off: `get_shapes()`/`get_points_tables()` caller contract unchanged; shapes and lazy points both use the
engine-based coordinator; dask left side is never realized/shuffled; small pandas annotation result is
broadcast; resolver order replaces the computing points-size sort; `_annotated.py` no longer imports
`TablesHandler`; `mask=` has no handler callers but remains API-compatible through Stage 5.

## 9. Stage 5 — docs, feature cleanup, full validation
Docs: `_annotated.py` module/class docstrings describe the coordinator, join-free engine-subplan invariant,
and the in-memory annotation-table/broadcast assumption; `%{how}s` substitution in
`shared/_docs/_substitutions.py:161-178` and `how` documented on `resolve_elements` /
`ElementResolver.from_inputs` / `build_element_requests`; document `how` precedence (a how-only query is
falsy; `how` must be given at the same precedence level as `column`/`where`) and that `left_on`/`right_on` are
IR/facade inputs but not plotting-style kwargs yet. `AGENTS.md` "Query" line adds
`backends/_spatial_frame.py` and the coordinator; `.claude/memories/query-module-map.md` records
`Logical`/`Join`/`JoinType`, engine refusal of relational joins, `SpatialFrameEngine`, coordinator, and
consumers; `query-docs-tests-conventions.md` records new baselines and `test__spatial_frame.py` as the parity
home. `cd docs && make html` (nitpicky) and fix cross-refs.

Feature cleanup/backlog to record: `Query` engine dispatch by data type / public `engine=` injection; share
`refuse_groupby` between backends; `get_points_tables` ordering policy; `tools/spatial.py:39` stale
`shapes_element_id=` kwarg; `_cluster_metrics.py:140` `get_data(adata, ...)` AnnData-positional path;
`_shapes_render.py:520` full-column `compute()` per render. Do **not** leave NA-semantics parity as a backlog —
that belongs to Stage 3 and must already be tested.

Keep `mask=` compatibility in this stage even though the annotation handler no longer uses it. The feature is
complete without removing that surface; API removal/deprecation is Stage 6 and can be skipped independently.

Verify: `uv run pytest tests -q`, `uv run pytest src/sidus -q`, `uv run ruff check src tests`,
`uv run pylint src/`, `uv run black src/sidus --check`, `uv run flake8 .`, docs build.

Hand-off: annotation joins are feature-complete, documented, and fully validated; direct engine execution of
joined plans fails loudly; resolver ranking is unchanged; table predicates/projections bind joins even without
projected table columns; shapes and points preserve their output contracts. Stage 6 is optional API cleanup.

## 10. Stage 6 — optional `mask=` API cleanup (compatibility-gated)
This stage is **not required** for the annotation-join feature. Before changing the surface, search internal
callers and apply Sidus' compatibility/release policy to decide whether `mask=` can be removed immediately or
should first be deprecated. Do not rely on this stage to create line-count headroom needed by Stages 1–5.

If removal is approved: remove `mask=` from `QueryEngine.select_data` (`_base.py:59-62`),
`AnnDataEngine.select_data` (`_anndata.py:918-957`, incl. the hold-over comment),
`SpatialFrameEngine.select_data`, `Query.data_from_query` (`_query.py:409-445`), and
`TablesHandler.get_data` (`_tables.py:245-289`); delete/update
`test__query.py::test_a_supplied_mask_narrows_the_selection` (`:247-251`) and
`test__anndata.py::test_a_mask_narrows_a_whole_layer_read_along_the_join_axis` (`:789-800`); re-check
`test__base.py` parity and all external/public documentation. If compatibility requires deprecation, keep the
parameter and warning in this stage instead of deleting it.

Verify: full query/handler suite plus the Stage 5 repository-wide checks appropriate to the changed files.

Hand-off: either `mask=` remains as a documented compatibility surface, is deprecated, or is removed by an
explicit API decision; no join feature behavior depends on this outcome.

## 11. v2 backlog (not in scope)
Coordinator mask algebra (table-only subtrees → key-labeled masks, spatial-frame-only → frame masks; `& | ~`
after alignment, unmatched → False, semantics per `how`); spatial joins (`Join` predicate on geometry,
aggregations); composite/pair keys; `outer`/`right`; join chaining (`Select.joins` > 1); frame
`Agg`/`groupby`; spatial-frame `on_sampleid`.

## 12. Risks / decisions for Ben (my recommendation in bold)
1. **DECIDED (Ben 2026-08-18): a bare ragged table predicate raises (engine `RAGGED_FILTER`); users must write
   `agg="any"/"all"`.** (Today `_annotated.py:93-95` reduced with an implicit `ak.any`; nothing relies on it.)
2. `on` must be an obs column for the unchanged engine to label output; match orders 2/5 can yield an obs
   *index* name → **v1 raises `NotImplementedError` in the coordinator** (not reachable with the fixtures).
3. `merge` drops `.attrs` (transforms) → **Stages 4A/4B restore them through one helper** (plotting depends on it).
4. **DECIDED (Ben 2026-08-18): SQL reading — region/sample restrictions are pre-join (ON) conditions, so
   unmatched geometries survive under `left`; a USER table predicate is post-join and drops them.** Ben also
   requires user-specifiable `left_on`/`right_on` in the IR (done in Stage 1; not exposed to plotting yet).
5. Sample restriction is new: **Stage 4A passes `element.sampleid` through loose `on_sampleid`.**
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
10. Line budgets: `_expr.py` 924 / `_anndata.py` 972 vs pylint 1000 — **keep the `Join` node and refusal guard
    compact; do not rely on optional Stage 6 `mask=` removal for headroom.**
11. **DECIDED (Ben 2026-08-18): Stage 0 keeps `Logical.safe_join` as the method name.**
12. Relational join safety: **compiler reject any `Select` carrying a `Join`; only the coordinator consumes it
    and creates join-free engine plans.** This preserves the current fail-loud compiler contract.
13. Resolver safety: **candidate ranking never performs join-key inference that can raise.** Unsupported or
    ambiguous keys fail only after the winning table is selected.
14. Annotation-column collisions: **v1 raises `SidusValueError`; table outputs never silently replace existing
    SpatialFrame columns (including geometry/point fields), and frame aliases do not silently overwrite.**
15. Join-index normalization: **drop NA table keys before categorical dtype casting**, then verify name and
    uniqueness.
16. Scale contract: **the SpatialFrame may be huge/lazy; the right-hand AnnData projection is in-memory and
    expected to fit, then broadcast for dask.** A huge/lazy right-hand relation is future scope.
17. `mask=` removal is an API decision, not feature plumbing: **Stage 6 is optional/compatibility-gated.**

## 13. Hand-off log (append per stage: date, agent, commit, what changed, surprises, next)

**Stage 0 — 2026-08-20, Claude (subagent-driven: Sonnet implementer + Sonnet task review + Haiku
scoped re-review). Uncommitted, awaiting Ben's diff review on `annotations-update`.** Renamed the
logical combinator `Join` → `Logical` per §3: `_ClauseT.LOGICAL="logical"`, `_normalize_operator`,
`compile_logical` (base + AnnData), `dsl.logical`, exports swapped, unions/`model_rebuild` updated,
`safe_join` kept (doctests call `Logical.safe_join`), "boolean logical operation" wording at
`_types.py`/`test__types.py`, `_ClauseT` docstring copy-paste fixed, `query-module-map.md` renamed
references updated. 16 files, +163/−143. Verified: 334 query tests, 24 doctests, 294 downstream
(elements/handlers/plotting, 3 skipped), ruff clean, pylint 10.00, both sweep passes clean (benign
`str.join` at `_query.py:358` only). Surprises: four query files are CRLF, not LF (§0 corrected,
commit 6963928); sweep regex misses method names with underscore-joined "join" — review caught four
stale test method names, all renamed. Next: Stage 1 after Ben reviews/commits this diff; names
`Join`/`join`/`compile_join` are free.