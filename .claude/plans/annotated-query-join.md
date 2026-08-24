# Plan: route shapes/points annotation joins through the query engine (2026-08-18; revised 2026-08-21)

Multi-session, multi-agent roadmap — **index file**. Shared context lives here (orientation,
fixed decisions, stage map, risks, hand-off log); each stage's instructions live in
`annotated-query-join-stage-<n>.md` beside this file. Read §0 and §1 here at the start of every
stage, then the stage file. Append a hand-off note to §13 here at the end of every stage.
Owner: Ben (beng1290). Status: **Stage 0 complete + verified (commit `fea595b`); Stage 1–2 plans
revised 2026-08-21 (key sources, ranking, compile guard); Ben ruled §12.23–25 the same day
(`Column.region_key`, singular `Select.join`, `dataconst.py` exception) and launched Stages 1–2
back-to-back.** Work branch: `annotation-update-1-2` (at `6473afd`, Ben's `_expr.py` docstring
tightening); Stages 1 and 2 run in ONE git worktree/branch off it, the subagent commits per task,
and Ben reviews that worktree after Stage 2 before it merges back.
Revision note (2026-08-21): Join is now Column-based; implicit annotation joins are resolver-synthesized from Column alignment metadata, with explicit Join reserved for non-inferable/differently named key mappings.
Split note (2026-08-21): the single plan file was split into this index plus one file per stage;
stage sections §§3–10 moved to the stage files, all other section numbers are unchanged.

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

**Repo facts.** `uv run ...` for all Python. Line endings: the repository stores LF for all text
files, enforced by `.gitattributes` (`* text=auto`; policy set 2026-08-21 — find the churn commit
via `git log --grep="normalize repository"`). Exceptions: `docs/make.bat` checks out CRLF and
`tests/data/**` is `-text` (vendor bytes kept exactly). Working-tree form follows each user's
`core.autocrlf`/`core.eol`; on this mac it is LF. Editors get LF for new files via
`.editorconfig`. Per-file CRLF cautions in older notes are obsolete. Invoke `sidus-python-conventions` (src),
`sidus-pytest-conventions` (tests), `sidus-documentation` (docstrings) before editing. Ben's test rulings
(`.claude/memories/query-docs-tests-conventions.md`): no IR-node construction/lambdas inside `pytest.param`
(raw grammar dicts/lists fine); one-line test docstrings; each behavior asserted once at the layer that owns
it; entry points test only what they add. Lint: `uv run ruff check`, `uv run pylint` (`too-many-lines`=1000;
`_expr.py` is 798 lines after the 2026-08-21 cleanup + Ben's docstring pass `6473afd`, `backends/_anndata.py` 973 — add nothing
bulky, never add a disable). Cleanup facts: `walk`/`walk_filtered` are free functions in `_utils.py`;
`_ClauseT`/`_SelectClauseT` live in `_types.py`; `INPUT_TYPE_ERROR`/`CONFIG_KEYS` live on
`_ParseQueryInput`; `Select._parse` is private. Sphinx is
nitpicky with autoapi: every `:class:`~.X`` must resolve. Baseline: `uv run pytest tests/tools/query
tests/tools/handlers/test__annotated.py tests/tools/elements/test__request_parsers.py -q` → 392 passed
(re-verified 2026-08-21 at `6473afd`, after the dev merge; the query suite alone is 334 + 25 doctests).
Ben reviews before anything merges; for Stages 1–2 (Ben, 2026-08-21) the subagent commits per task on
one shared worktree/branch and Ben reviews that worktree after Stage 2 (later stages: one stage =
one branch, review before merge).

**Fixed contracts (do not change).**
- Element/table selection — the **implicit-path behavior** is the contract, pinned by
  `tests/tools/elements/test__request_parsers.py::TestAnnotatedParser`; the code is not frozen
  (Ben, 2026-08-21: the earlier "byte-for-byte" wording is withdrawn — Stage 2 parameterizes the
  ranking by the join's explicit keys, decisions 21–22). Anchors (line refs at `6473afd`):
  `_AnnotationParser._parse_queries` (`elements/_request_parsers.py:425`),
  `_split_direct_element_matches` (`:406`), `_get_annotation_target_from_tables` (`:367`),
  `RegionTableMatchOrder` (`:291`), `_check_region_table_keys` (`:327`),
  `ElementCandidate.is_table_valid` (`elements/_request_set.py:90`).
- Engine seam: `query/backends/_base.py:35-76` (labeled containers; cross-engine joins live above engines).
  A relational `Join` is coordinator-only: direct execution of any `Select` carrying a relational join must
  fail loudly (guard: `BaseQueryCompiler.refuse_join`, decision 23);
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

## 1. Decisions (Ben, 2026-08-18; updated 2026-08-21) — fixed, do not relitigate
1. Mixed plans (spatial-frame-held + table-held columns/predicates in one Query) fully supported.
2. `Column` is the source of truth for annotation location/alignment. For a table-side column,
   `field` is the requested value, `instance_key` is the key on that column's own relation by which the
   result is instance-aligned, `region_key` is the table region-key field used with the already-known spatial
   `element_id` to identify/restrict the annotating relation, and `table_name` is pinned by the resolver.
   The common SpatialData annotation case therefore already contains the relationship information needed
   to infer a join once the resolver knows the target spatial element.
3. Relational `Join` is a separate Select clause but does not duplicate Column metadata. V1 is
   `Join(left: Column | None, right: Column | None, how: JoinType)`. No independent `table_name`,
   `region_key`, string `left_on`, or string `right_on` lives on `Join`.
4. Common annotation joins are implicit: after resolving a table-side `Column`, the resolver uses the same
   instance-key matching logic it uses today to find the spatial-frame key and synthesizes
   `Join(left=<spatial key Column>, right=<annotation instance-key Column>, how=...)`. An explicit
   `Join(left=Column(...), right=Column(...))` is the escape hatch when the mapping cannot be inferred or
   the left/right key names differ.
5. Resolved alignment invariant: every table-side `Column` participating in the v1 annotation relation has
   `column.instance_key == join.right.field`; it resolves to the same right table/axis and compatible
   `region_key` metadata as `join.right`. The resolver establishes this invariant. The coordinator may validate
   it defensively but never stamps or repairs `instance_key`.
6. `how` is relation-level policy, not projection metadata. It lives once in the IR (user convenience
   `how=`); v1 = `inner` (default) + `left`. Do not put `how` on individual Columns. WHERE is post-join
   (SQL-style): a user table predicate drops unmatched rows under `left` too; `how` changes only the
   projection merge.
7. Region/sample restrictions are relationship restrictions applied before the relational merge. When the
   resolved right key has a usable `Column.region_key`, table rows are restricted by
   `<join.right.region_key> == element_id`; sample restriction is only via loose `on_sampleid`. The spatial
   `element_id` stays external resolver/handler context and is not duplicated into the Join IR.
8. (revised 2026-08-21) Resolver element/table selection and the implicit-path ranking *behavior* are
   fixed contracts; the ranking code may consult an explicit join's keys (decision 22) but never
   raises. Join construction/binding happens only after the winning annotating table has been
   selected, so unsupported/ambiguous key mappings cannot change which table wins.
9. Points↔tables supported; dask (≥100M rows) is NEVER realized — broadcast `dd.merge` on the resolved left
   key, no `set_index`/shuffle/`compute`; fix the `get_points_tables` size sort. The right-hand AnnData
   projection is an in-memory pandas object expected to fit in memory.
10. New spatial-frame `QueryEngine` (`backends/_spatial_frame.py`) over pandas/GeoDataFrame/dask via
    `BaseQueryCompiler`; spatial-frame `on_sampleid` is a no-op in v1; spatial-frame `Agg`/`groupby` may
    raise `NotImplementedError` in v1.
11. Cross-side predicates: v1 AND-split (top-level AND flattened; table-only subtrees → table sub-plan;
    spatial-frame-only → spatial-frame engine; subtrees mixing sides under OR/NOT → `NotImplementedError`).
    v2 = coordinator mask algebra.
12. Table sub-plan runs `Query` directly on `sdata[join.right.table_name]`; no second resolver pass and no
    per-element `TablesHandler`. `TablesHandler.masks_from_query/get_data` remain the table-only surface.
13. Coordinator lives in `_annotated.py`; caller-facing output contract unchanged.
14. Relational joins are never silently ignored. A joined `Select` executed directly on an engine raises;
    the coordinator consumes the resolved Join and constructs join-free engine sub-plans.
15. User-facing API keeps both levels: existing `column=`, `where=`, `groupby=`/other clause kwargs remain
    convenient; a full `Query`/`query=` form is the uniform complete surface for explicit joins. Both
    normalize to one IR. Supplying a full `query=` together with overlapping clause kwargs is an error.
    `how=` remains a common-case convenience; advanced left/right key mapping lives inside `Join`, not as
    handler-level `left_on=`/`right_on=` kwargs.
16. V1 supports one annotation relation / one equijoin. Table-side Columns requiring different tables,
    axes, instance keys, or incompatible region locators require multiple relations and raise rather than
    guessing. A single differently named left/right equijoin is supported in v1.
17. Multi-session/multi-agent staged plan; hand-off notes per stage; cross-side mask algebra, spatial joins,
    arbitrary composite keys, and multiple relations remain v2 backlog.
18. (Ben, 2026-08-21) `Column.region_key` is a new first-class Column field added in Stage 1, reachable
    like the other field inputs: raw mapping grammar, `dsl.col()`. Named `region_key`, not `region`,
    because `region` collides with the raw grammar (§12.23).
19. (Ben, 2026-08-21; verified in code) Tuple `instance_key` means the `(region, instance_key)` pair —
    the AnnData engine labels it as a MultiIndex ("instance ids repeat across regions, so the pair is
    what identifies rows"). On the annotation-join path the resolver normalizes the pair into
    `region_key` + scalar `instance_key` at binding (disagreeing explicit `region_key` raises); `join.right.field` and
    the alignment invariant stay scalar. Direct table reads keep the MultiIndex labeling unchanged.
20. (Ben, 2026-08-21) Relation policy that cannot bind is an attachment failure, not a new error path:
    the query never attaches (`mark_query_attached` unset) and the existing
    `ResolvedValidator.validate_queries` (`elements/_request_set.py:497-526`) raises. Nothing exits the
    resolver attached with `Join.is_bound` false. Join-bearing queries never attach to table-element
    candidates; on the table-only surface (`TablesHandler`, direct table `Query.execute`) they raise,
    with the Stage-1 engine refusal as the backstop.
21. (Ben, 2026-08-21) Join key sources. Implicit join (no `join`, or policy-only `Join(how=)`): the
    keys are the annotating table's `instance_key` and `region_key` (`get_table_keys`), matched to the
    element by the existing lookup. Explicit `Join(left=Column, right=Column)`: the alignment key on
    each side is that Column's `field`, and the region key is still the table's region key. The
    existing instance-key lookup runs only when the join carries no key Columns.
22. (Ben, 2026-08-21) The ranking code in `_request_parsers.py` is not frozen: Stage 2 parameterizes
    it by the join (explicit keys rank by the right key's presence on the table) and returns a match
    record carrying the keys; the implicit path's behavior stays pinned by the existing tests;
    ranking never raises — binding after the winner does.
23. (2026-08-21, verified in code) The compiler protocol cannot reject a joined plan by itself:
    dispatch is per node and `compile_select` never visits the join clause, so a default
    `compile_join` is unreachable. Stage 1 adds one shared guard, `BaseQueryCompiler.refuse_join`,
    called at `compile()` dispatch (every backend) and from `AnnDataEngine._as_select`
    (`select_masks`/`on_sampleid` compile clauses piecemeal). `NotImplementedError`, in-module.

## 2. Stage map

| Stage | Goal | Main files | Needs | Hand-off |
|---|---|---|---|---|
| 0 ✅ | Rename logical `Join` → `Logical` | `tools/query/*`, tests, `.claude/memories/query-module-map.md` | — | `Logical`, `_ClauseT.LOGICAL`, `dsl.logical`, `compile_logical`; names `Join/join/compile_join` free |
| 1 | Column-based relational `Join`, `JoinType`, `how=`/explicit `join=` grammar, `Select.join`, `Column.region_key` | `_types.py`, `_expr.py`, `_parser.py`, `_query.py`, `dsl.py`, `_compiler.py`, `backends/_anndata.py` (`_as_select` guard), `dataconst.py` (two lines), tests | 0 | compact `Join(left: Column, right: Column, how)` IR; `Query.join`/`with_join`; common case may carry only policy until resolver synthesis; `BaseQueryCompiler.refuse_join` makes direct engine execution fail loudly |
| 2 | Resolver synthesizes/validates the Join from resolved annotation `Column`s; ranking parameterized by explicit keys | `elements/_request_parsers.py`, `elements/_request_set.py` (`is_table_valid`), tests | 1 | implicit path ranks/binds as today (keys = table `instance_key`/`region_key`); explicit keys are the Column fields; `Column.instance_key == join.right.field`; ranking never raises |
| 3 | `SpatialFrameEngine`/`SpatialFrameCompiler` (pandas/GeoDataFrame/dask, lazy); `Query.execute(sampleid=)` | `backends/_spatial_frame.py`, `exceptions/_query.py`, `_query.py`, tests | 0,1 | spatial-frame masks/projections with AnnData semantic parity; joined plans rejected |
| 4A | Coordinator: `partition_select` split (no special type) + table execution + shapes/GeoDataFrame join | `handlers/_annotated.py`, `query/_utils.py`, tests | 1,2,3 | join-free sub-plans from one backend-neutral split; consumes resolved Column/Join alignment without mutation; shapes path live |
| 4B | Lazy points/dask broadcast join + sort fix | `handlers/_annotated.py`, tests | 4A | points↔table path live without computing the SpatialFrame; resolver order preserved |
| 5 | Docs, feature cleanup, full validation, backlog | docs/docstrings, AGENTS.md, memories | 4B | implicit vs explicit join model documented; `mask=` still compatible |
| 6 | Optional `mask=` API cleanup after compatibility check | query backends/facade, `_tables.py`, tests | 5 | remove/deprecate only if compatibility policy allows; not required by join feature |

Stage instructions: `annotated-query-join-stage-<n>.md` for `n` in `0` (complete), `1`, `2`, `3`,
`4a`, `4b`, `5`, `6`.

Per stage: tests green → ruff/pylint clean on touched files → hand-off note appended to §13 of this
index → Ben reviews → commit.

## 3–10. Stage details

Moved to the per-stage files listed in §2. Section numbers §§3–10 are retired so that §11–§13
below keep their historical numbers.

## 11. v2 backlog (not in scope)
Coordinator mask algebra for cross-side OR/NOT; spatial joins/geometry predicates and spatial aggregation;
arbitrary multi-column/composite key joins; `outer`/`right`; join chaining (widening `Select.join` to a tuple); multiple
independent annotation relations in one Select; frame `Agg`/`groupby`; spatial-frame `on_sampleid`; huge/lazy
right-hand relations. A **single equijoin with differently named left/right fields is v1**, not backlog.

## 12. Risks / decisions for Ben (my recommendation in bold)
1. **DECIDED (Ben 2026-08-18): a bare ragged table predicate raises (`RAGGED_FILTER`); users must explicitly
   reduce with `agg="any"/"all"`.**
2. If `join.right.field` resolves only to an AnnData obs-index key the unchanged engine cannot use for labeled
   projection, **v1 raises `NotImplementedError` in the coordinator** rather than changing engine semantics.
3. `merge` drops `.attrs` → **Stages 4A/4B restore transformations through one helper.**
4. **DECIDED: region/sample restrictions are relationship/pre-merge conditions; USER table predicates are
   post-join WHERE semantics.** Region restriction is derived from `join.right.region_key` + known `element_id`,
   not a separate Join field.
5. Sample restriction passes `element.sampleid` through loose `on_sampleid`.
6. Duplicate right-table keys after region/sample restriction would multiply a geometry → **v1 raises
   `SidusValueError`**. Repeated left keys (e.g. many points per instance) are normal and retained.
7. **DECIDED: `get_points_tables` iterates resolver order**; shapes keep the existing size sort.
8. **`how` belongs once to Join/query, never to Column.** A policy-only `Join(how=...)` needs a relation-bearing
   query before it can be resolved; explicit left/right mapping can itself define a meaningful relation.
9. `outer`/`right` are not declared in v1.
10. Keep the compact Join/refusal guard inside current line budgets; optional Stage-6 API cleanup is not
    required for headroom.
11. **DECIDED: Stage 0 keeps `Logical.safe_join`.**
12. **Engines reject any Select carrying a relational Join; only the coordinator consumes it and creates
    join-free subplans.**
13. **Candidate ranking never raises.** It may consult explicit join keys (right-key presence on the table)
    and returns a match record; winning table first, binding (which may raise) second.
14. **Annotation outputs never silently overwrite existing SpatialFrame fields.** Collision raises.
15. **Drop NA right keys before categorical dtype casting**, then verify key name and uniqueness.
16. **SpatialFrame may be huge/lazy; right AnnData projection is in-memory and broadcast.** Huge/lazy right
    relations are future scope.
17. `mask=` removal is optional/compatibility-gated Stage 6.
18. **Column owns annotation location/alignment; Join only maps two key Columns and carries `how`.** Do not
    duplicate table name, region key, or string key names on Join.
19. **Resolved invariant: each table-side `column.instance_key == join.right.field`, with the same right
    table/axis and compatible region metadata.** Resolver establishes it; coordinator validates only.
20. **Ordinary annotation Columns synthesize Join automatically; explicit `Join(left=Column(...),
    right=Column(...))` is the escape hatch for differently named/non-inferable mappings.**
21. If table-side Columns resolve to multiple relations/instance keys, **v1 raises rather than guessing.**
22. **Keep clause kwargs plus full `Query`/`query=`.** Normalize both to one IR and reject overlapping mixed
    forms; advanced key mapping belongs inside Join, not top-level `left_on=`/`right_on=` args.
23. **DECIDED (Ben, 2026-08-21): the field is `Column.region_key`.** Background — `Column.region` collides with the raw grammar: `_ParseQueryInput.CONFIG_KEYS`
    is built from `Column.model_fields`, so a field named `region` turns `column={"phenotype": {},
    "region": {}}` and `where={"region": [...]}` into single-column configs (an existing resolver test
    breaks; `region` is the common shapes column). **Recommend naming the field `region_key`**
    (spatialdata's term); alternative: keep `region` and subtract it from `CONFIG_KEYS`.
24. **DECIDED (Ben, 2026-08-21): `Select.join: Join | None` (singular)** instead of
    `joins: tuple[Join, ...]`: one relation in v1, clause-enum value = field name = grammar key, no
    arity validator; v2 chaining can widen it (no IR is persisted).
25. **DECIDED (Ben, 2026-08-21): two-line `dataconst.py` exception approved** (`QueryCONST.HOW`, `CLAUSE_KEYS += JOIN`)
    to the "query module only" rule, because `Query.QUERY_KEYS`/`QueryNormalizer` must know the keys
    and a literal breaks the constants convention; fallback is a module-local constant.

## 13. Hand-off log (append per stage: date, agent, commit, what changed, surprises, next)
- **2026-08-21 — Stage 0 — commit `fea595b` (branch `annotations-update`).** Logical rename complete:
  `Logical` (`kind="logical"`, `_ClauseT.LOGICAL`), `dsl.logical`/`and_`/`or_`/`not_` return `Logical`,
  `BaseQueryCompiler.compile_logical` + `AnnDataCompiler.compile_logical`, `Logical.safe_join` kept
  (decision §12.11); names `Join`/`join`/`compile_join` free for Stage 1. Re-verified 2026-08-21:
  334 query tests + 24 doctests + 381 combined baseline green; ruff clean; pylint 10.00; no `Join`
  identifiers remain in `tools/query` src or tests. Surprises: plan repo-facts drifted on line
  endings — six query files are CRLF (corrected in §0); query baseline is 334, not 340 (six tests
  consolidated pre-commit); the sweep grep needs `def test_.*join` too because underscore-joined
  names evade `\b` (a benign `str.join` hit remains, noted in `7e250ce`). Next: Stage 1
  (Column-based relational Join IR) — not started, awaiting Ben's go.
- **2026-08-21 — plan review before Stage 1 (no code).** Branch for Stages 1–2: `annotation-update-1-2`
  at `6473afd` (Ben tightened `_expr.py` docstrings; 798 lines). Baselines re-verified: query 334,
  doctests 25, combined 392 (this index previously said 24/381 — stale after the dev merge). Stage 1:
  compiler-guard decision recorded (decision 23), `Query` seam details (`__bool__` includes the join,
  `walk_query()` = data clauses, normalizer overlap error), task breakdown, OPEN-1..3 (§12.23–25).
  Stage 2: "byte-for-byte" withdrawn; key sources fixed (decisions 21–22); match record + binding
  flow; task breakdown. Execution mode agreed in principle: one git worktree/branch per stage,
  subagent commits per task, Ben reviews the worktree before it merges into `annotation-update-1-2`.
  Ben ruled the same day (`region_key`; singular `join`; `dataconst.py` exception) and asked for
  Stages 1–2 back-to-back in one worktree, reviewed after Stage 2 — launched.
- **2026-08-21 — Stage 3 / 4A / 4B plan edits (no code, not launched; Ben to review).** Stage 3
  restructured for clarity (goal / scope / design table / semantics / tests / tasks; content
  unchanged, the join refusal is inherited from Stage 1). Stage 4A: `_SplitPlan` removed per Ben —
  options A (two `Select`s from a backend-neutral `partition_select` in `query/_utils.py`,
  recommended), B (`dict[table_name, Select]`, the v2 generalization), C (engine `accepts`) are
  written up with trade-offs; the v1 `residual` slot is dropped (YAGNI — decision 11 raises on
  mixed-side OR/NOT). Stage 4B: status line + task breakdown only.
- **2026-08-21 — Stage 1 implemented on worktree branch `annotated-join-stages-1-2` (NOT merged; Ben
  reviews first).** Commits on top of `6473afd`: `9465de8` (JoinType + clause enums), `a36e24a`
  (`Column.region_key`, `Join`, `Select.join`, `compile_join` stub), `63707ca` (`refuse_join` at
  dispatch + `AnnDataEngine._as_select`), `484b930` + `628012e` (`how=`/`join=` grammar, `Query.join`/
  `with_join`, data-clause `walk_query`, normalizer overlap guard, `QueryCONST.HOW`/`CLAUSE_KEYS`),
  `7d5872d` (`dsl.join`, `select/query(how=, join=)`, `col(region_key=)`). Verified on the worktree:
  black/ruff/flake8 clean, pylint 10.00, query 377 + 29 doctests, combined set 435, elements+handlers
  green. Per-task reviews: T1–T4 approved (T4 after one fix round); T5 review was still running when
  Ben asked to stop. Final whole-branch review not run; Stage 2 not launched (briefs drafted under
  `.superpowers/sdd/annotated-query-join-stage-2/`). Controller rulings (ledger
  `.superpowers/sdd/annotated-query-join-stage-1/progress.md`): R1 `compile_join` stub in T2; R2
  `region_key` last Column field; R3 `JoinType` not exported; R4 hand-off note by controller; R5 manual
  `git worktree add`; R6 T6 = controller verification; R7 parser `SidusValueError` / normalizer
  `TypeError`; T1 forward-ref `:class:`~.Join`` accepted. Ben: usage was enormous — next stage runs
  lean (see memory `lean-subagent-execution`). Next: Ben reviews the worktree, decides merge + Stage 2 mode.
