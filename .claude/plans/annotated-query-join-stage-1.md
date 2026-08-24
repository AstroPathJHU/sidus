# Stage 1 — Column-based relational `Join`, `JoinType`, `how=` / explicit `join=` grammar

Part of the annotated-query-join plan; read `annotated-query-join.md` §0 Orientation and
§1 Decisions first (risks: §12; append the hand-off note to §13 there). Needs: Stage 0 (complete).
Revised 2026-08-21 (plan review before launch): scope rule, compiler-guard decision, `Query`
seam details, task breakdown; OPEN-1..3 resolved by Ben the same day: `Column.region_key`,
singular `Select.join`, the two-line `dataconst.py` exception approved.

## Scope rule (Ben, 2026-08-21)

Stage 1 changes live in `src/sidus/tools/query/**` and `tests/tools/query/**` **only**.
- `logging/exceptions` is not touched: the refusal below raises `NotImplementedError`, the same
  family `BaseQueryCompiler._unsupported` and `_SelectEvaluator.refuse_groupby` use. Stage 5 may
  promote it to a `CompileError` constant.
- `shared/_constants/dataconst.py` is outside the module. `QueryCONST.JOIN = "join"` already
  exists, but `how` has no constant and `CLAUSE_KEYS` (only consumer: `Query.QUERY_KEYS`) lacks
  `JOIN`. **OPEN-3 (approved by Ben, 2026-08-21):** a two-line exception — `HOW = "how"` and
  `CLAUSE_KEYS = (COLUMN, WHERE, GROUPBY, JOIN)` — because `QueryNormalizer` must recognise
  `join`/`how` as query keys and the constants convention forbids a literal. Touch nothing else
  in that file.
- Do **not** add top-level `left_on`, `right_on`, or region query keys; explicit relationship
  keys are `Column` expressions inside `Join`.

## `tools/query/_types.py`

Post-cleanup home of `_ClauseT`/`_SelectClauseT`, so the re-added member lands here too:
```python
class JoinType(BaseStrEnum):
    """How a relational Join combines the spatial relation with an annotating relation."""

    INNER = "inner"
    LEFT = "left"
```
`outer`/`right` are not declared in v1. Add `_ClauseT.JOIN = "join"` (node discriminator) and
`_SelectClauseT.JOIN = "join"` — the `_SelectClauseT` docstring says values double as the `Select`
field each clause fills, which is why the field below is the singular `join`.

## `tools/query/_expr.py` — `Column` relationship metadata

`Column` is the source of truth for annotation location/alignment (decision 2):
- `Column.field`: value/key field on that Column's own relation;
- `Column.instance_key`: key by which values produced from that relation are instance-aligned;
- `Column.region_key`: the annotating table's region-key field, used with the known spatial
  element id to identify/restrict the relation (decision 18 adds it in this stage);
- `Column.table_name`: resolver-pinned container identity.

Current fields: `field`, `id_column`, `layer_name`, `table_key`, `table_name`, `dtype`,
`instance_key: str | tuple[str, str] | None`, `namespace`. Add `region_key: str | None = None`
after `instance_key`, reachable like the other field inputs: raw mapping grammar, `dsl.col()`.

**Why `region_key`, not `region` (Ben, 2026-08-21; OPEN-1 resolved).** `_ParseQueryInput.CONFIG_KEYS`
is `frozenset(Column.model_fields) | ...`, and `_parse_mapping` treats a mapping as *one column's
configuration* as soon as any key is in `CONFIG_KEYS`. A Column field literally named `region`
would make `column={"phenotype": {}, "region": {}}` (pinned today by
`tests/tools/elements/test__request_parsers.py::TestAnnotatedParser::test_multiple_columns_inputs`)
and the in-use grammar `where={"region": [...]}` parse as a single Column config instead of naming
the `region` data column. `region_key` is spatialdata's own term
(`get_table_keys(table) -> (region, region_key, instance_key)`), cannot collide with a data column
in practice, and needs no parser special case. It joins `CONFIG_KEYS`/`QUERY_KEYS` automatically —
intended.

Tuple `instance_key` is the `(region, instance_key)` pair — verified 2026-08-21: the AnnData
engine labels such a projection with a `pd.MultiIndex` (`_anndata.py:654-663`;
`backends/test__anndata.py::TestInstanceKeyIndex`). Direct table reads keep that labeling
unchanged; on the annotation-join path the resolver normalizes the pair into `region_key` +
scalar `instance_key` at binding (Stage 2), so `join.right.field` and the alignment invariant
stay scalar.

## `tools/query/_expr.py` — the `Join` node and the `Select` clause

After the Stage-0 `Logical` rename, add a compact relational node (place it after `Logical`,
before `Select`; no `model_rebuild` entry is needed because `Column` is defined above it):
```python
class Join(Expr):
    """One relational equijoin between two relation-key Columns."""

    left: Column | None = None
    right: Column | None = None
    how: JoinType = JoinType.INNER
    kind: Literal[_ClauseT.JOIN] = _ClauseT.JOIN

    @property
    def is_bound(self) -> bool:
        return (
            self.left is not None
            and self.right is not None
            and self.right.table_name is not None
        )
```
No `Join.table_name`, no region field on `Join`, no string `left_on`/`right_on`, no independent stored
`on` field. `left`/`right` accept raw Column mappings through pydantic (`Column._validate_mapping`
folds `name` etc.), so the raw join grammar is `{"left": {"field": ...}, "right": {...}, "how": ...}`.
`Join(how=...)` is valid unresolved relation policy; the resolver synthesizes its key Columns from
an ordinary annotation Column (Stage 2). Advanced/non-inferable equijoins use explicit keys:
```python
Join(
    left=Column(field="alternative"),
    right=Column(field="cell_id", region_key="regions"),
    how="left",
)
```
and the resolver pins/validates `right.table_name` through the same annotation-resolution path as
projected or predicate Columns.

`Select.join: Join | None = None` — singular (Ben, 2026-08-21; OPEN-2 resolved). v1 supports
exactly one relation (decision 16), the `_SelectClauseT` value equals the field name *and* the
grammar key (`join=`), `Query.join` is a plain read, and no "at most one" validator is needed.
v2 chaining (§11) widens the field later — no IR is persisted, so that is a sweep, not a format
break. `_utils.walk` descends into the `join` field automatically (it walks every
expression-valued field, tuple or single).

## `_parser.py` / `_query.py`

- `_ParseQueryInput.parse_inputs(column, where, groupby, column_fields, join=None, how=None)`.
  One small classmethod `_parse_join(join, how) -> Join | None`: a built `Join` passes through; a
  mapping validates through `Join.model_validate`; `how` alone normalizes to `Join(how=how)`;
  `join` **and** `how` together raise `SidusValueError` with a `DUPLICATE_POLICY` ClassVar message
  (reject duplicate policy instead of defining precedence); neither → `None`. `how`/`join` are not
  routed through `_walk` — they are not predicate/projection grammar.
- `Query._build_root`: pop `join`/`how` beside `column`/`where`/`groupby` and forward them.
  `Query(root=..., how=...)` already raises `MIXED_INPUT_ERROR` (config non-empty) — pin it.
- `Query.QUERY_KEYS` gains `join` and `how` (via `CLAUSE_KEYS`/`QueryCONST.HOW`; `region_key`
  joins `CONFIG_KEYS` automatically). `QueryNormalizer._split_config`: when `query=`
  is present **and** any other `QUERY_KEYS` key is present, raise (today the overlapping keys are
  silently pocketed into `base_config`). This is the "full `query=` plus overlapping clause kwargs
  rejected" rule for the one entry point that accepts both.
- `Query.join -> Join | None`; `Query.with_join(join) -> Self` revalidates through the model
  (`Select` has `revalidate_instances="always"`) and preserves `source_token`, mirroring
  `with_columns`.
- `Query.__bool__` also returns `True` when `root.join is not None`. Verified why: element
  candidates drop falsy queries (`ElementCandidate.get_query_config_with_source` tests
  `if config.query`), so a `how=`-only query would otherwise vanish silently instead of reaching
  Stage 2's attachment failure (§2D).
- `Query.walk_query(clause_type=None)` walks the **data clauses** (`column`, `where`, `groupby`);
  the relational join is walked only on request, `walk_query("join")`. Rationale: every caller
  today (`__len__`, `as_string`, `with_columns(columns=None)`, `is_table_valid`,
  `_split_direct_element_matches`, the "names no field" guard) means the columns the query reads,
  and join keys are relation metadata — the left key is element-held and must never be bound to a
  table. Also walk a clause that is a single `Expr` (`where`, `join`) — today a non-tuple,
  non-WHERE clause yields nothing. Document both in the docstring.
- A policy-only `Join(how=...)` does not make an otherwise empty query useful (no relation to
  resolve); an explicit key-bearing Join may be meaningful with no projection (inner match-only).
  What happens when relation policy never binds is a resolver concern (Stage 2 §2D): the IR
  accepts an unbound Join; `Join.is_bound` is the post-resolution invariant.

## `dsl.py` / `__init__.py`

`join(left=None, right=None, how="inner") -> Join`; `select(..., how=None, join=None)` and
`query(...)` forward through `parse_inputs`; `col()` gains `region_key` in `Column` field order. Export `Join`, `JoinType`, `join` (module docstring of `__init__.py` lists the nodes).

Public facade: keep current `column=`, `where=`, `groupby=`/etc. convenience args; the full
`Query`/`query=` form is the uniform input for explicit Join. Do not force ordinary annotation
queries to construct a Join, and do not add join-key kwargs to plotting/handler functions.
Name-collision check (2026-08-21): the only other `how` in the package is
`plotting/_spatial/_shapes_styles.py` `DatashaderStyle.how` (datashader's shade method), which
lives in style kwargs, not element/query configs — the executor greps `SpatialPlot`'s kwarg routing
once to confirm no style path feeds `QueryNormalizer`.

## Compiler / engine refusal — decided 2026-08-21

**Why the protocol layer does not reject a joined plan by itself (verified).**
`BaseQueryCompiler.compile(expr)` dispatches only the node it is handed; descending into children
is each `compile_<kind>` method's job. `AnnDataCompiler.compile_select` (`_anndata.py:827-863`)
compiles `column`, checks `groupby`, compiles `where` — it never reads a join clause. A default
`compile_join -> NotImplementedError` fires only if something calls `compile(join)`, and nothing
would, so a joined `Select` would compile and execute as if it were join-free: exactly the silent
skip decision 14 forbids. A guard is required.

**Placement — one guard, two seams:**
```python
class BaseQueryCompiler[...](Protocol):
    JOINED_PLAN: ClassVar[str] = (
        "%s cannot compile a plan carrying a relational join; joins are resolved above "
        "the engines and an engine receives join-free sub-plans."
    )

    def refuse_join(self, expr: Expr) -> None:
        """Reject a plan that carries a relational join. A join-capable backend overrides this."""
        if isinstance(expr, Select) and expr.join is not None:
            raise NotImplementedError(self.JOINED_PLAN % type(self).__name__)

    def compile(self, expr: Expr) -> CompiledExprGeneric:
        self.refuse_join(expr)
        ...  # existing dispatch

    def compile_join(self, expr: Join) -> CompiledExprGeneric:
        """Compile a relational join. Raises NotImplementedError unless a subclass overrides."""
        return self._unsupported(expr)
```
1. `BaseQueryCompiler.compile` — covers `compile`/`execute`/`select_data` on every backend, present
   and future, without each `compile_select` remembering to call it (Stage 3's
   `SpatialFrameCompiler` inherits it; its plan is updated to say so).
2. `AnnDataEngine._as_select` calls `self._compiler.refuse_join(selectable)` — covers
   `select_masks` and `on_sampleid`, which compile clauses piecemeal and never hand the `Select`
   itself to `compile` (`select_masks` even returns `None` before compiling when `where is None`).
`compile_join` exists so `test__compiler.py::test_the_ir_is_pure_data_with_a_method_per_node`
(`nodes == methods`) keeps holding; add `Join()` to `test_dispatch_reaches_the_method_for_every_kind`.

## Tests (homes per `.claude/memories/query-docs-tests-conventions.md`)

- `test__types.py`: `JoinType` parsing/unknown values (extend the existing enum matrices).
- `test__expr.py`: `Join()` / `Join(how="left")` unbound; explicit left/right Columns; `is_bound`;
  raw left/right mappings validate to Columns; differently named left/right fields accepted;
  `Select(join=...)` round-trips in `TestNodeSerialization`; `region_key` constructs and
  serializes on `Column`.
- `test__parser.py`: `how=` alone → `Join(how=...)`; raw join grammar builds Column keys;
  `join=` + `how=` → `DUPLICATE_POLICY`; no top-level string-key grammar.
- `test__query.py`: `Query(how=...)`/`Query(join=...)` route to `root.join`; `Query(root=..., how=...)`
  → `MIXED_INPUT_ERROR`; `Query.join`/`with_join` preserve `source_token`; `bool(Query(how=...))`
  is `True`; `walk_query()` excludes join keys and `walk_query("join")` yields them;
  `QueryNormalizer` raises on `query=` + overlapping query key and still splits `how`/`join` out
  of a flat config; serialization round trip with a join.
- `test__compiler.py`: `NullCompiler`/`PartialCompiler` raise on `Select(join=Join())` and on a
  bound join (`JOINED_PLAN`), `compile(Join())` raises `'join'`; structural test still passes.
- `backends/test__anndata.py` (one test, parametrized over `execute`/`select_data`/`select_masks`
  with an unbound and a bound join): direct execution raises loudly.
  `backends/test__base.py`: the seam signature test is unchanged (no protocol params added).
- `test_dsl.py`: `join()`/`select(how=)`/`select(join=)` forward only.

Verify: `uv run pytest tests/tools/query -q` (baseline 334) and `uv run pytest src/sidus/tools/query
-q` (25 doctests); `uv run pytest tests/tools/elements tests/tools/handlers -q` (no src change
there, but `walk_query`/`__bool__`/grammar changes must keep them green); ruff/pylint on
`src/sidus/tools/query tests/tools/query`. Keep `_expr.py` under the line budget (798 lines at
`6473afd`; pylint `too-many-lines` max is 1000).

## Task breakdown (execution order; one commit per task on the stage worktree)

1. **Vocabulary** — `_types.py` (`JoinType`, `_ClauseT.JOIN`, `_SelectClauseT.JOIN`) +
   `test__types.py`.
2. **IR** — `_expr.py` (`Column.region_key`, `Join`, `Select.join`) + `test__expr.py`.
3. **Refusal** — `_compiler.py` (`JOINED_PLAN`, `refuse_join`, `compile_join`, dispatch call),
   `backends/_anndata.py` (`_as_select` guard) + `test__compiler.py`, `backends/test__anndata.py`.
4. **Grammar and facade** — `_parser.py` (`_parse_join`, `parse_inputs`), `_query.py`
   (`_build_root`, `QUERY_KEYS`, `join`, `with_join`, `__bool__`, `walk_query`, normalizer overlap
   error), `dataconst.py` (approved two-line exception) + `test__parser.py`, `test__query.py`.
5. **dsl and exports** — `dsl.py` (`join`, `select`/`query` kwargs, `col` `region_key`),
   `__init__.py` + `test_dsl.py`; doctests.
6. **Verify and hand off** — full Stage-1 verify above, lint, append the §13 hand-off note.

Hand-off: `JoinType.{INNER,LEFT}`; `Join(left: Column | None, right: Column | None, how)`;
`Select.join`; `Query.join`/`with_join`; common annotation queries need no explicit key mapping;
differently named/non-inferable keys use two Columns; no duplicate relation metadata lives on
Join; every engine rejects a joined Select directly (`BaseQueryCompiler.refuse_join`).
