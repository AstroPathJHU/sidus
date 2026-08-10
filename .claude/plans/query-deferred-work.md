# Query module deferred work (approved 2026-08-10)

Behavior changes for `src/sidus/tools/query/`, approved by Ben from measured findings.
Supersedes the previous version of this file — in particular, the old proposal to flip
`CompiledExpr.axis` to the query axis is dropped: the semantics in `CompiledExpr`'s
docstring (`_compiler.py:26-64`) are settled (`axis` = axis the data comes from,
`query_axis` = result alignment). Run AFTER the docs+tests stages
(`query-docs-tests-00-overview.md`) so the characterization baseline exists first.

Context for implementers: read `.claude/memories/query-module-map.md`,
`query-module-consumers.md`, and `query-known-issues.md`. Baseline: 316 tests + 11
doctests green.

---

## 1. `id_column` replaces `var_column` (unlocks the 4th axis branch)

**Decision:** Rename `Column.var_column` → `id_column` with pydantic
`AliasChoices("id_column", "obs_column", "var_column")` (the IR already sets
`validate_by_name=True` / `validate_by_alias=True`). `id_column` names the column, on
whichever axis frame it resolves to, that identifies `field`; the compiler uses it to
locate a feature/entity position on either axis.

**Today:** three of four (query_axis × identifier-home) branches work — obs query + var
name, obs query + `var_column` feature, var query + obs name. The 4th (identifier via an
obs *column* on a var-axis query) dies with raw
`KeyError: 'Field A is not valid for table key A.obs.'` because
`Column.column_key` (`_expr.py:314`) only lets `var_column` win at var/no container.

**Changes:**
- `_expr.Column`: field rename + alias config; `column_key` lets `id_column` win when the
  column is addressed at either axis frame or no container (mirror the current var rule on
  obs).
- `dsl.col`: parameter becomes `id_column`; keep accepting `obs_column`/`var_column`
  keywords (forward to the model; plain aliases, no deprecation warning — per approval).
- `backends/_anndata.py:123`: `lookup = table_key[expr.id_column or None]` (mechanism
  already frame-agnostic).
- `CompileError.MISSING_FIELD` text (`logging/exceptions/_misc.py:55-61`): rewrite the
  var_column grammar guidance around `id_column`.
- Serialization: old dumps carrying `var_column` keys must still validate (alias covers
  this — add a round-trip test).

**Scope containment (verified):** the elements module never names Column fields; plotting
styles read only `.field`/`.column_key`. No changes outside the query module.

**Tests:** update `backends/test__anndata.py::TestJoinEvaluation::test_accepts_var_columns`
(the old canary) to the new name; add 4th-branch tests — var-axis data read and var-axis
filter identified via an obs column — plus the alias round-trip.

---

## 2. Cross-axis and own-axis error contract

**Decision (Ben):** this is an error-message question. Raise a cross-axis error — either
`CompileError.CROSS_AXIS` or a NEW message — when a cross-axis *metadata column* is
requested; `CROSS_AXIS`/`NO_AGGREGATOR` were created for something else and may be
irrelevant, so prefer whichever message reads best and delete the other if it ends up
unused.

**Today:**
- Var metadata on an obs query (`where={"field": "feature_type", ...}`) raises
  `MISSING_FIELD` ("'feature_type' not found in table key A.var") though the field exists —
  conflated with a genuinely missing field. The distinguishing condition in
  `_AnnDataExpr.from_table`: the field resolves to the other axis's frame but is a COLUMN
  of that frame rather than a value in `table_key[id_column or None]`.
- Own-axis name reads (`Query(column="var2").data_from_query(A, axis="var")`) escape as raw
  `KeyError: 'var2'` from `data_from_table` — error-contract hole; wrap in a `CompileError`
  with a message explaining that an axis *name* is not a column on its own axis.

**Changes:** three-way distinction in `from_table` when the resolved frame is the other
axis — (a) field found in the id lookup → feature read (works today); (b) field is a column
of that frame → cross-axis error; (c) neither → `MISSING_FIELD` (then accurate). Plus the
own-axis `CompileError` wrap. Audit `CROSS_AXIS`/`NO_AGGREGATOR`: wire or delete.

**Tests:** one per branch; keep an accurate-`MISSING_FIELD` case.

---

## 3. Expression right-hand sides in `Where` (column-to-column comparisons)

**Decision:** approved — element-wise comparison; the value is compiled when it is an
`Expr` instead of a literal.

**Today:** `Where(column=col("a"), value=col("b"))` validates for eq/ne (`value: Any`) but
the compiler compares element-wise against the pydantic node object → silent all-False
mask. Numeric operators reject Expr values at validation (`OperationInputError`).

**Changes:**
- `Where._validate_value` (`_expr.py:581`): exempt `Expr` values from the arity/type
  checks for every operator.
- `AnnDataCompiler.compile_where` (`backends/_anndata.py:579`): when `expr.value` is an
  `Expr`, compile it and evaluate `operator(left_read, right_read)` element-wise; both
  sides must resolve to compatible axes (reuse the `_LogicalEvaluator.axes` /
  `MIXED_AXIS` rule) and compatible shapes.
- Check serialization: a `Where` whose `Any` value holds a node must round-trip through
  `model_dump()`/`model_validate()` with the node reconstructed (the `value` field has no
  discriminator — verify, and add one if dumps come back as plain dicts).

**Tests:** eq/gt between two obs columns; obs column vs feature read; mixed-axis pair
raises; round-trip.

---

## 4. Alias carried through projection

**Decision:** approved. Aliases currently do nothing at execution and must name outputs.

**Today:** `compile_alias` (`_anndata.py:575-577`) discards the name;
`_SelectEvaluator.project` (line 541) names frame columns `field or node.kind`, so an
aliased column projects as a column literally named `"alias"`; two aliased Aggs both name
`"agg"` and crash the frame build (`ValueError: If using all scalar values, you must pass
an index`); a single aliased column returns a bare unlabeled read.

**Changes:** carry the name on the compiled artifact (e.g. a `name: str | None` slot on
`CompiledExpr`, set by `compile_alias`); `project` naming precedence
`alias name > field > kind`; fix the all-scalar frame build (one-row frame or Series —
implementer's call, tested either way); a lone aliased projection returns a labeled
container when the read supports one (`pd.Series(name=...)`).

**Tests:** frame column names with aliases; two aliased scalar Aggs side by side (the
current crash); lone aliased read labeling.

---

## 5. Bitwise operators: keep and fix

**Decision (Ben):** keep `Operator.BITWISE_AND`/`BITWISE_OR` and make them work.

**Today:** metadata reads return `pandas.arrays.NumpyExtensionArray`, and
`operator.and_(array, int)` raises `TypeError`; on numpy matrix reads the ops run but
return an int 0/1 array, not booleans (positional-indexing hazard when used as a mask).

**Changes:** in `_OperatorEvaluator`, route bitwise ops through numpy
(`ExtensionArray.to_numpy()` first), and cast the predicate result to bool (nonzero bit →
`True`) so `kind="mask"` artifacts are genuinely boolean. Float inputs: numpy raises
`TypeError` for bitwise on floats — surface that as a clear error (operator requires
integer-typed data) rather than a raw numpy message. `Where.NUMERICAL_OPS` single-Number
value validation stays.

**Tests:** int obs column, int matrix/feature read, layer read, bool-dtype mask output
asserted exactly, float column raises the clear error.

---

## 6. Restore the empty-plan fallback in `select_data`

**Decision (Ben):** remove the error raised and restore the previous fallback — an empty
plan returns the full default layer.

**Today:** `compile_select` raises `NOOP_SELECT` for a plan with no columns and no filter,
so `Query().data_from_query(A)` errors and the documented fallback branch in `select_data`
(`_anndata.py:734-744`, `compiled is None`) is dead — while the docstrings still promise
the fallback.

**Changes:** an empty `Select` reaching `select_data` returns the primary matrix
(`A.X`) — either compile it to the whole-matrix read artifact
(equivalent of `Column(layer_name="X", table_key="layers")`, axis `None`) or special-case
in `select_data`; the spans-both-axes mask slicing (lines 745-750, including the
`values[:, selector]` var-axis branch) becomes live again. Resolve the hold-over comment
(lines 739-742) in the same change. `NOOP_SELECT` (`_misc.py:82`) then likely becomes
unused — delete it if nothing else raises it (`select_masks` returns `None` before
compiling when there is no filter, so it is unaffected).

**Tests:** `Query().data_from_query(A)` returns `A.X`; obs-axis mask slices rows; var-axis
mask slices columns (covers `_anndata.py:749`); docstring fallback sentences (deliberately
left untouched by the docs stages) become true.

---

## 7. `Column.dtype` redocumentation (record only — actioned in docs stages)

**Decision (Ben):** the docstring is wrong, the code is right. `dtype` is matched against
the table's datatype key (`get_sidus_keys(table)[0]`) as a gating coordinate — it is not a
value dtype. Corrected wording lands in stage 01 (`dsl.col` + `_expr.Column` Args) and
stage 06 (`get_query_keys`).

---

## 8. Dead-code removals

- `QueryEngine.__init__` body (`backends/_base.py:32-35`): instantiates a Protocol and
  would raise if ever run; every concrete engine overrides `__init__`. Remove the body.
- `_parser._walk_mapping` line 86 (`if key in Select.CONFIG_KEYS`): unreachable —
  `_parse_mapping` returns early for any mapping containing a config key before
  `_walk_mapping` runs per-pair. **Precondition (Ben):** the `{"a": <scalar|list|float>}`
  grammar must be pinned and green first. Status: string-scalar and list shapes are pinned
  in `test_entry_builds_one_comparison`; the numeric-scalar param is added by stage 02
  (parse verified correct 2026-08-10: `{"score": 2.5}` → EQ 2.5). Remove only after stage
  02 lands.
- `handlers/_tables.py:255`: docstring names `:class:`~.TablesSelector`` (removed class) —
  reword around `Query.data_from_query`. (Outside the query module; one-line fix.)
- `NOOP_SELECT` message if item 6 leaves it unraised.

**Kept deliberately (future use, per Ben):** `Column.namespace` (future backends),
`CompiledExpr.sampleid` (future multi-sample labeling), `_ClauseT.SELECT`/`ORDERBY`
(reserved clauses).

---

## 9. Integration backlog (context for the geopandas/dask backends and sqlalchemy ORM)

Not scheduled; recorded so the backend work starts with eyes open:

- No handler-layer test drives `where=` (`tests/tools/handlers/test__annotated.py` covers
  `column=` joins only).
- `tools/cluster` `get_data(layer_name=...)` call sites have zero test coverage.
- `SpatialPlot` `column=`/`where=` kwargs have no test at the plot layer.
- `_annotated._query_anno_table_where` applies `element.query.map.where` with a direct
  `.isin` engine bypass — fold into the query backends when the geopandas/dask joins
  reroute through them.
- Outer/left/right join semantics for the future geopandas/dask backends are unspecified
  (distinct from item 3, which is comparison sides within one table).
