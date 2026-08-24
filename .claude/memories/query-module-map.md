---
name: query-module-map
description: Architecture map of src/sidus/tools/query — dataflow, per-file inventory, settled design decisions, semantics, consumers, and out-of-module anchors (current at 6473afd, 2026-08-21)
metadata:
  type: project
---

# Query module map (`src/sidus/tools/query/`)

Backend-neutral query engine for tables. Baseline (re-verified 2026-08-21 at
`6473afd` on `annotation-update-1-2` — Ben's branch for Stages 1–2, =
`annotations-update` + his `_expr.py` docstring tightening; history: stage-0
fea595b + LF normalization + plan split + pre-Stage-1 cleanup + dev merged in
(elements review, docs extensions, handler docs; repo not-slow suite 1408 +
31 doctests green post-merge) — line-ending policy is LF in repo via
.gitattributes, see the plan index §0): **334 tests + 25 doctests green** (a
doctest was added to `Expr.alias`); with `handlers/test__annotated.py` +
`elements/test__request_parsers.py` the combined run is 392;
ruff/black/flake8 clean, pylint 10.00, 99% coverage with only the intentional
misses (`_expr.py` 531-532, `_query.py` 154, `_utils.py` 39 — the same three
branches as before, renumbered/relocated by the cleanup; `_anndata.py` at
100%). The logical combinator is `Logical` (`_ClauseT.LOGICAL`, `dsl.logical`,
`compile_logical`; `safe_join` kept) — annotated-query-join Stage 0, committed
fea595b. Pre-Stage-1 cleanup (Ben-requested, 2026-08-21):
`walk`/`walk_filtered` moved off `Expr` to free functions in new `_utils.py`;
`_ClauseT`/`_SelectClauseT` moved to `_types.py`; `INPUT_TYPE_ERROR`/
`CONFIG_KEYS` moved off `Select` onto `_ParseQueryInput`; `Select.parse` →
`Select._parse`; non-public docstrings shortened; Ben's `6473afd` tightened
the module and `Expr` docstrings. `_expr.py` is 798 lines.
Active work: `.claude/plans/annotated-query-join.md` (index: shared context +
hand-off log; stage instructions split into
`annotated-query-join-stage-{0,1,2,3,4a,4b,5,6}.md`; Stage 0 complete; Stage 1
= Column-based relational `Join` — Stage 1–2 plans revised 2026-08-21 and Ben
ruled §12.23–25 (`Column.region_key` because `region` collides with the raw
grammar; singular `Select.join`; two-line `dataconst.py` exception); Stages
1–2 launched together in one worktree off `annotation-update-1-2`, Ben
reviews after Stage 2); older ledger:
`.claude/plans/query-outstanding-issues.md`.

**Design rule (Ben, settled — do not reopen):** raw input grammar and prebuilt
IR/dsl nodes are **either-or** per entry, with one opening: a prebuilt `Projection`
passed ALONE to a raw entry point passes through, and a non-`Agg` prebuilt may be
wrapped by a requested reduction. Prebuilt + field inputs, prebuilt `Agg` +
reduction, or a mapping input raise `_PREBUILT_CONFLICT`. Other settled decisions:
**D1** prebuilt-alone accepted (`agg(prebuilt_agg)` raises — the factory's `all`
default competes; fine for now); **D2** agreeing `var_column`/`obs_column`/
`id_column` duplicates collapse, disagreement raises `KEY_CONFLICT`; **D3** ragged
masks keep option-type `None` end to end — reductions resolve missing at
aggregation (skip + `fill_none(False)`, empty rows False), direct masks carry
`None`. Float bitwise raising numpy's raw `TypeError` is intended.
**Sampleid is a loose label (Ben, 2026-08-14):** `on_sampleid` skips filtering
when the table does not carry the requested sampleid — the label aliases element
selection rather than naming tables, so an unmatched label means "no constraint",
never "no rows"; strict behavior is an explicit `where` clause. Terminology:
the kwargs that locate a column are **"field inputs"**, never "coordinates".

Dataflow: user grammar (str | mapping | list) or dsl/IR nodes
→ `_parser._ParseQueryInput.parse_inputs` (raw grammar only; built nodes pass through)
→ `_expr.Select` root (frozen pydantic IR)
→ `_query.Query` (`RootModel[Select]` + `source_token` + private `_engine`)
→ `backends._base.QueryEngine` protocol
→ `backends._anndata.AnnDataEngine` → `AnnDataCompiler` → `_AnnDataExpr` closures.

| File | Owns |
| --- | --- |
| `_types.py` | `Operator` (comparisons incl. bitwise), `LogicalOperator`, `AggregateOperator`; symbolic aliases; unknown input raises clean `ValueError`; `_ClauseT` (node discriminators) and `_SelectClauseT` (select clauses) live here too |
| `_expr.py` | IR nodes (798 lines). `Expr` (`.alias(label)`; traversal lives in `_utils.py`), `ValueExpression.as_projection` (raw entries or ONE lone prebuilt), `Alias(expression, label)`, `Column` (aliases fold into `id_column`; `column_key` property), `PredicateExpression` (`&`/`\|`/`~`; `__bool__` raises), `Where` (canonicalization; `PAIRWISE_OPS` accept `Expr` right sides, membership/`between`/`Alias`/`Select` values reject), `Agg`, `Logical.safe_join`, `Select` (`_parse` splits constrained and aliased-constrained columns into `where`; groupby conditions raise), unions `Predicate`/`Projection`/`Expression` |
| `_utils.py` | Free functions `walk(expr)` / `walk_filtered(expr, expr_type=None, attr=None)` — depth-first tree traversal, moved off `Expr` 2026-08-21. Consumers: `Query.walk_query`, `AnnDataEngine.on_sampleid`, plotting `_shapes_styles` plot titles; tests in `test__utils.py` |
| `_parser.py` | `_ParseQueryInput`: string → unconstrained `Where`; mapping → comparison or logical grouping; sequence → OR-join in WHERE, tuple elsewhere (nested sequences raise); built nodes pass through (`Select` reduced to the named clause); owns `INPUT_TYPE_ERROR` and `CONFIG_KEYS` (moved off `Select`, also read by `Query.QUERY_KEYS`). 100% covered |
| `_compiler.py` | `CompiledExpr` frozen dataclass (`fn \| None`, `return_type: values/computed/scalar`, `field`/`label`/`instance_key`, `name` property = `label or field or column_key`); `BaseQueryCompiler[CompiledExprT]` dispatches `compile_<kind>`, default raises `NotImplementedError` |
| `_query.py` | `Query`: `_build_root`, unhashable, `__eq__` ignores token, **`get_labels(clause_type)`** (shared label seam: alias label wins, reductions/comparisons dig to their column, logical nodes flatten, comparison right sides never contribute; `labels` = its column case — a bare unaliased reduction labels by its inner field, matching frame naming) vs `fields` (all referenced columns in the column clause), `walk_query`, `with_columns`, `masks_from_query`/`data_from_query`/`execute`, `_engine: type[QueryEngine] = AnnDataEngine` routes all ops; `QueryNormalizer` splits query keys from base config. Plotting `_get_filter_label` consumes `get_labels("where")` |
| `dsl.py` | `col`, `alias`, `agg`, `where`, `select`, `logical`/`and_`/`or_`/`not_`, `query`. `select` gates use `is not None` so predicates are never truth-tested |
| `backends/_base.py` | `QueryEngine[DataT, CompiledExprT]` protocol: `select_masks`/`select_data`/`on_sampleid`/`compile`/`execute` |
| `backends/_anndata.py` | `get_query_keys`, `_AnnDataExpr.from_table` (+`_get_valid_axis_index`; cross-axis error contract), `_AnnDataSelector`, `_OperatorEvaluator` (`evaluate`, `evaluate_pairwise`/`_check_pair` for expression right sides, `_awk_is_in`), `_LogicalEvaluator`, `_AggEvaluator`, `_SelectEvaluator` (`refuse_groupby`, `validate_mask_query`, `project`), `AnnDataCompiler` (empty plan → `X` fallback), `AnnDataEngine` (`select_data` mask param pending removal — comment says don't grow tests) |

**Expression right sides (landed, fc1901f):** `Where.value: Expression | Any`
(left-to-right; kind-carrying mappings reconstruct, kindless stay literal).
`Where.PAIRWISE_OPS` (eq/ne/gt/lt/ge/le/bitwise) accept `Expr` values;
membership/`between` take literals; `Alias`/`Select` values reject.
`compile_where` compiles the right side once; `evaluate_pairwise` judges outputs
(`_check_pair`: both-ragged compatibility, flat-vector outer-length match, dense
shape equality → `CompileError.INCOMPATIBLE_COMPARISON`); `None` propagates.
Scalars — including 0-d reductions — broadcast against ragged sides too
(fixed and pinned in 0dfab51). `CompiledExpr.__call__` guards `fn is None`
(`CompileError.UNSET_FN`).

**Mask contract (M3, settled + implemented 2026-08-14):** `compile_where`/
`compile_logical` derive `return_type` from operands — 0-d filters are `"scalar"`
and refuse as masks everywhere (`NOT_A_MASK`); a 2-D (both-axes: `axis is None
and not is_ragged`) mask raises `CompileError.SPANNING_FILTER` when applied to
an axis-aligned or ragged projection, and applies to a 2-D projection as a
shape-preserving `np.ma` masked array (masked where False; `.filled(0)` for the
raster form); raw masks still return from where-only paths
(`masks_from_query`/`select_masks` validate with `applying=False`).

## Axis and ragged semantics (settled — defer to code)

`axis` = axis the data comes from; `query_axis` = axis the result aligns to; all
four branches work. Cross-axis errors are `CompileLookUpError` branches (below).
`Column.column_key`: `id_column` wins for `None` or any axis-bearing `table_key`.
Ragged (`obsm`, `":"` in the key): predicates preserve option types; string
membership restores it via `ak.mask`; resolution happens at aggregation
(`mask_identity=True` → `fill_none(False)` → numpy; missing SKIPPED, empty rows
False); a direct ragged mask carries `None` (D3).

## Out-of-module anchors

- Exceptions moved to `src/sidus/logging/exceptions/_query.py` (exported from
  `sidus.logging.exceptions`): `CompileError` (`MIXED_AXIS`, `MIXED_SOURCE`,
  `RAGGED_FILTER`, `NOT_A_MASK`, `INCOMPATIBLE_COMPARISON`), `InvalidDtypeError`,
  `CompileLookUpError` (`INVALID_FIELD` + `CROSS_AXIS_COLUMN`/`OWN_AXIS_NAME`/
  `NON_UNIQUE_ID`/`COULD_NOT_RESOLVE`). `MISSING_FIELD` no longer exists.
- `_verify_table_key`: `src/sidus/utils/_tables.py` (message now names
  `id_column`/`var_column`/`obs_column`).
- Constants: `QueryCONST` (`dataconst.py`).

## Consumers (verified 2026-08-13; line numbers approximate)

- `tools/handlers/_tables.py` ~229-296 — `TablesHandler.masks_from_query()`/
  `get_data()` wrap `Query(...)`; the sole handler→engine bridge.
- `tools/handlers/_annotated.py` — `_query_anno_table_where` applies
  `query.map.where` via a direct `.isin` (engine bypass); `get_table_annotation`
  is the table→shapes/points join; all output-name sites use `query.labels`.
  Future: reroute these geopandas/dask joins through query backends, later a
  sqlalchemy ORM backend.
- `plotting/_spatial/_shapes_styles.py` — builds `Query(column=..., where=...)`
  from style kwargs; reads `query.map.column[0].field`; `plot_title` walks the
  filter via `_utils.walk_filtered(where, Where)`.
- `plotting/_spatial/_base_styles.py` ~153-172 — relies on `Query.__bool__`;
  line ~164 tests `value.fields` (empty for aliased-only queries — open issue).
- `tools/cluster/_cluster_metrics.py`, `cluster/spagcn_method.py` —
  `tables.get_data(layer_name=...)` whole-layer reads; no test coverage anywhere.
- Elements flow: `elements/_elements.py` (`ElementRequest.kwargs: QueryNormalizer`;
  `AnnotatedElement.query`), attachment in `elements/_request_parsers.py`
  (`with_columns` rebinding, `_validate_table_name_consistency`),
  `elements/_request_set.py` (`is_table_valid` gates attachment via
  `get_query_keys`). The elements module never names `Column`'s individual fields,
  so `Column` renames stay contained to query + plotting styles.
- Integration tests that pin query behavior (do not run during query-only stages):
  `tests/tools/handlers/test__annotated.py`, `tests/plotting/_spatial/
  test__shapes_styles.py`/`test__base_styles.py`, `tests/tools/elements/
  test__request_set.py`/`test__request_parsers.py`/`test__elements.py`/
  `test__resolver.py`, `tests/utils/test__tables.py::TestGetOneTableValueKey`.
- Grammar shapes in real use: bare string `column="phenotype"`; mappings
  `where={"region": [...]}`/`{"response": "CR"}`; list `column=[...]`; flat config
  keys (`layer_name=...`). No operator-string form anywhere.

Related: [[query-docs-tests-conventions]]

## Stage 1 relational Join — landed on worktree branch `annotated-join-stages-1-2` (2026-08-21, unmerged)

`_types.py`: `JoinType` (inner/left), `_ClauseT.JOIN`, `_SelectClauseT.JOIN`. `_expr.py` (~860 lines):
`Column.region_key` (last field), `Join(left, right, how)` + `is_bound`, `Select.join: Join | None`.
`_compiler.py`: `BaseQueryCompiler.refuse_join` called at `compile()` dispatch + `compile_join` stub;
`backends/_anndata.py`: `_as_select` refuses joined plans (covers `select_masks`/`on_sampleid`).
`_parser.py`: `_parse_join` (`how` alone → policy-only Join; `join`+`how` → `DUPLICATE_POLICY`).
`_query.py`: `Query.join`, `with_join`, `__bool__` counts the join, `walk_query()` = data clauses
(`DATA_CLAUSES`), `walk_query("join")` on request, `QUERY_KEYS` gains `join`/`how`/`region_key`,
`QueryNormalizer.MIXED_QUERY_ERROR`. `dsl.py`: `join()`, `select/query(how=, join=)`,
`col(region_key=)`; `__init__` exports `Join`, `join`. `dataconst.py`: `QueryCONST.HOW`,
`CLAUSE_KEYS += JOIN`. Suite there: 377 tests + 29 doctests. Update the table above once merged.
