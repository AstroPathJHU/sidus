# Query module — outstanding issues and test consolidation (2026-08-14)

Review of `src/sidus/tools/query` and `tests/tools/query`. This file replaces every
prior `query-*` plan; issues only, no implementations. Updated after the fix round
at 0dfab51 (Ben: scalar-vs-ragged broadcast, error-string typos, labels routing),
the follow-up minor fixes, and the §5 consolidation — all now committed through
`882620e` (see §5).

**Baseline (882620e):** 390 tests + doctests green; ruff clean; pylint clean
(the `too-many-lines` push blocker is closed — `backends/test__anndata.py` is
under 1000 lines after Ben's manual pass); coverage 99% (misses: `_expr.py` 147,
613-614; `_query.py` 153 — all intentional-or-trivial, see §3).

**Prior plan queues:** everything from the docs/tests plan and query-task-3 landed
and is pinned (verified against the suite and coverage). The `_parser.py`
config-key dead branch from the old ledger is gone/covered. What survives from the
old ledgers is carried into §1.

## 1. Open behavior items (carried forward)

- **Engine injection** — public `engine=` constructor and `Query.compile`;
  `Query._engine` PrivateAttr already routes all operations. NOTE: the old spec
  `.agents/plans/04-query-engine-injection.md` no longer exists anywhere; needs a respec.
- **`select_data` `mask` parameter removal** — pending shapes/points joins routing
  through the engine (`_anndata.py` ~947-954 comment; do not grow tests around it).
- **Scalar/2-D mask contract (M3) — RESOLVED (implemented 2026-08-14, uncommitted).**
  `compile_where`/`compile_join` derive `return_type` from their operands, so 0-d
  filters are typed `"scalar"` and refuse as masks everywhere (`NOT_A_MASK`); a
  2-D mask over an axis-aligned or ragged projection raises
  `CompileError.SPANNING_FILTER` at compile; a 2-D mask over a 2-D projection
  applies as a shape-preserving `np.ma` masked array (Ben's ruling — stored zeros
  stay distinguishable, reductions skip masked entries, `.filled(0)` recovers the
  raster form); raw masks still return from where-only paths. All pinned.
  (The `_eval_pandas` bitwise extension-array return is also FIXED — every branch
  returns `np.ndarray`, `<NA>` → False.)
- **Integration backlog (unscheduled):** no handler-layer `where=` test; no test on
  `tools/cluster` `get_data(layer_name=...)` call sites; no plot-layer
  `column=`/`where=` test; `_annotated._query_anno_table_where` `.isin` engine
  bypass; outer/left/right join semantics unspecified for future backends.

## 2. New issues (this review)

Resolved since first writing: the scalar-vs-ragged `_check_pair` bug (fixed and
pinned in 0dfab51), the `CompileLookUpError` message typos (0dfab51 + axis/axes
sweep), the `refuse_groupby` typo, and the missing `CompiledExpr.fn` guard (now
raises `CompileError.UNSET_FN`, pinned in `test__compiler.py`).

- **SETTLED — `on_sampleid` skips unknown samples by design (Ben, 2026-08-14):**
  `sampleid` is a loose label/alias for element selection, not a strict key the
  table is named by; a table that does not carry the label is returned unfiltered,
  and strict behavior is an explicit `where` clause. Pinned by
  `test_ignores_an_unknown_sample`.
- **RESOLVED — plot-title double label (implemented 2026-08-14, uncommitted):**
  `Query.get_labels(clause_type)` is the shared label seam (alias label wins;
  reductions and comparisons dig to the column beneath; joins flatten in order;
  comparison right sides never contribute; unnamed projections omitted); `labels`
  delegates as the column-clause case, and `_get_filter_label` consumes
  `get_labels("where")`. Semantic delta, pinned: a bare unaliased reduction in the
  column clause now labels by its inner field (matches frame naming) instead of
  being omitted. Residual quirk, accepted: `plot_title` still iterates
  `walk_filtered(Where)`, so a `Where` used as a comparison's right side would get
  its own "filtered on" entry — styles never build that shape today.

## 3. Coverage remainders (decide: pin or leave)

- `_query.py:153` — `__eq__` returning `NotImplemented` for non-queries.
- `_expr.py:613-614` — unreachable `case _` default in `_is_operator_value_valid`
  (every `Operator` member has a case).
- `_expr.py:147` — `walk_filtered` no-filter passthrough.

## 4. Docstrings to update — DONE (2026-08-14, uncommitted)

All items below were applied (the change-log prose sweep landed with the §5
consolidation pass). Kept for reference:

- `_types.py` module docstring: "stored on the member as **and** `alias` attribute".
- `_query.py` `Query.__bool__`: "…so the chained form **failed** for every query…"
  is change-log prose about the old implementation; state current behavior only.
- `backends/_anndata.py` `select_data` Raises: claims a fallback "returns before
  anything is compiled" — that fallback moved into `compile_select`; stale.
- `backends/_anndata.py` `_is_ragged`: "Check if **the the** expression for a
  ragged field." — garbled summary.
- `backends/_anndata.py` `_LogicalEvaluator.get_keys`: "The first **none None** key".
  (The `_check_pair`/`evaluate_pairwise` entries from this list are done.)
- `tests/…/test__compiler.py` module docstring: "Checks if a node was added without
  a matching compiler method is added." — garbled.
- Test docstrings generally: strip change-log/"Regression:"/"Previously" paragraphs
  (inventory in §5; the sweep is part of the consolidation pass).

## 5. Test consolidation (the pylint-driven pass) — EXECUTED AND COMMITTED

Applied by two subagent passes (≈400 lines cut), then Ben's manual pass on
`backends/test__anndata.py` (≈200 more lines: pattern cleanup, class reorder to
match source construction order, `TestBitwiseOperators`/`TestExpressionOperands`
merged into `TestWhereEvaluation`) — committed as `c869a6f`, `eeb384a`,
`8891e93`, `882620e`. The pylint `too-many-lines` gate is closed without raising
the limit. Suite at 390 tests, collects clean.

**Superseded by §6** — the remaining bloat is structural (entry-point
re-testing), not per-file duplication. Original per-file spec kept below for
reference only; do not re-execute it.

**Rules for the whole pass**

- No expression/node construction and no lambdas inside `pytest.param` blocks.
  Pass primitives or sentinel keys and build in the test body — pattern:
  `tests/tools/elements/test__request_set.py` and
  `test__expr.py::TestAsProjection::test_every_accepted_projection_shape_builds`.
- One-line test docstrings (at most +1-2 lines); no essays, no inline comment blocks
  replacing docstrings.
- Behavior homes: IR validation/canonicalization → `test__expr`; raw grammar →
  `test__parser`; dsl factories prove forwarding only → `test_dsl`;
  evaluation/compile errors → `backends/test__anndata`; `Query` facade behavior
  (root building, provenance, labels/fields, kwargs folding, sampleid, mask
  passthrough) → `test__query`.
- One serialization suite: node round trips in `test__expr`, one facade round trip
  in `test__query`; drop the rest.

**backends/test__anndata.py (1420 → <1000)**

- Delete the dead `TestLayerStorageTypes.BUILDERS` ClassVar (never referenced; the
  fixture params duplicate it).
- Alias behavior is pinned in six places (489, 495, 552, 797, 955, 961, plus 1051):
  merge the labeling assertions (reads-same-values, compiled name, lone labeled
  Series, frame column name, instance-key retention) into one parametrized test;
  keep aliased-condition-split (961) and ragged-stays-unlabeled (1051) as their own
  behaviors.
- Drop the select-level noop params (841-847) — noop is pinned at the mask level
  (73-75) and at the IR level.
- Drop `test_accepts_var_columns` (363) — duplicate of the four-axis-branches read
  plus the compiled-metadata assertions.
- Merge `TestCrossAxisErrorContract` (374-393) and `TestColumnSelection`'s raise
  cases (519-550) into one parametrized error-contract matrix; parametrize the
  var/obs mirror pair `test_a_column_named_only_by_its_field_inputs{,_on_obs}`.
- `test_a_flat_left_ragged_right_pair…` (211): the first sub-case's result is
  unused and asserts nothing; keep the raise and the reduced-fix case.
- Convert lambda/node param blocks to primitives: 247 (bitwise), 295 and 349
  (joins — 349 builds `where(...)` nodes directly in the decorator), 454 (column
  reads), 650 (storage fixture), 833 and 919 (select — 919 builds nodes directly).
- Fold the three bitwise-and container reads into one param set beside the operator
  matrix; keep the float-raise and or-dtype tests.
- Move the two agg-based ragged pins (1305, 1312) from `TestRaggedSemantics` into
  `TestRaggedReduction`.
- Replace the weak `test_not_in_treats_missing_the_same_on_both_paths` assertion
  (`out[positions]` vs `zeros_like` degenerates to `[None] == [None]`) with the
  real contract, or fold it into the direct-mask pin.
- Strip change-log docstrings: 89, 215, 441, 607, 936, 1002, 1012.

**test__query.py (623)**

- Rebuild param blocks that construct objects: 33-53 (`col()` calls), 79-95
  (lambdas), 234-239 (lambdas).
- Delete evaluation duplicates owned by the backend: `TestMasksFromQueryReduction`'s
  reduce matrix (dup of `TestAggEvaluation`/mask tests), `TestMasksFromQueryRagged`
  (identical expected list to `TestRaggedSemantics`), and the sibling-keys case of
  the axis matrix (parser behavior). Keep one obs and one var `masks_from_query`
  pass-through case.
- `TestMaskApplicationOrder` pins `compile_select`'s mask-ordering — house it at
  the backend (or here), not implicitly at both layers.
- Delete `test_combines_a_supplied_mask` (no mask is supplied; duplicates the axis
  case; docstring wrong) and `test_empty_query_returns_the_supplied_mask`
  (misnamed; the `None` return is the whole assertion).
- `test_keeps_an_explicit_sample_predicate` asserts only construction equality —
  extend it through `masks_from_query(sampleid=…)` to prove non-duplication, or drop.
- `test_returns_from_a_non_categorical_string_field`: wrong docstring (copied),
  wrong class, duplicates backend string-metadata coverage — delete or relocate.
- Reduce `test_expression_operands_round_trip` to one case (node preservation is
  `test__expr`'s job).
- Strip change-log docstrings: 134, 354, 381, 425, 493, 586.

**test__parser.py (306)**

- Merge the float/int `scalar-implies-eq` params into the one scalar case.
- Fold `test_groupings…_sequences_of_mixed_shapes_as_or` into the parametrized
  groupings test.
- `test_one_operand_behavior`: keep the parser-owned facts (sequence OR-join,
  `not` wrap, None dropped from raw input); drop what `TestSafeJoin` already pins.
- Fold `test_entry_builds_one_comparison_from_named_keys` into
  `TestFlatConfigDisambiguation`.
- Fold `test_a_built_agg_predicate_survives_the_where_clause` into the built-node
  passthrough test as a param.

**test__expr.py (599)**

- Convert the two lambda param blocks (109-113, 331-338) to sentinel-key style.
- Merge `TestWhereExpressionOperands`' rejection matrix (364-396) into
  `TestWhereConstruction`'s rejection matrix — one Where-value rejection table.
- Parametrize `TestSelectClauseSplit`'s plain/aliased × constrained/noop quartet.

**test_dsl.py (302)**

- Factories prove forwarding only: slim `TestWhereConstruction` (canonicalization
  owned by `test__expr`) and the compose assert in `TestAggConstruction`.
- Drop `TestPlanSerialization` (round trips owned by `test__expr`; unique raw
  shapes, if any, belong in `test__parser`).
- Replace the dunder lambdas (75-77) with operator-string params.

**test__types.py / test__compiler.py / backends/test__base.py** — structure is
fine; trim the long docstrings (`TestIsLogical`, module intros) only.

After the pass: re-run pylint (`useless-suppression` is enabled — re-check
`# pylint: disable` headers still apply), coverage, and doctests.

## 6. Entry-point ownership pass — EXECUTED AND COMMITTED

Applied and verified on top of 882620e, since committed (in history at baeaf74;
re-verified 2026-08-20): suite 390 → **334 tests** (340 at hand-off, six more
consolidated before commit), all green; 24 doctests; ruff clean; pylint 10.00;
coverage 99% with only the intentional misses (`_anndata.py` back to 100% — the
§5-lost lines 571/600-601 and the join `MIXED_AXIS` raise were re-pinned at the
backend, `_query.py:196` at the facade). Original spec below.

Full spec: `~/.claude/plans/i-want-you-to-vast-dijkstra.md`. Root cause of the
remaining bloat: every entry point into the execution layer re-tests the full
behavior matrix. Ruling: **each layer/entry point asserts only the behavior it
adds** — `execute` ≡ `compile(x)(table)` ≡ `select_data(x, mask=None)` is one
path with three spellings, so each expression shape gets exactly one spelling;
`select_masks` owns only its `None` return + `validate_mask_query`; `select_data`
owns only the `mask=` branch; the `Query` facade owns root building, kwargs
folding, labels, provenance, the sampleid seam, column-prepend, and one smoke
test per execution method. Headline actions: merge the anndata resolution
pass/fail rows into one matrix; container matrix iterates the whole-layer read
only (feature-per-container deleted); `TestReadsAreNotCopied` folded into
existing tests/fixture params; `TestMaskApplicationOrder` moves to the backend;
`TestDataFromQuery`/`TestMasksFromQuery` cut to the behavior they add; dsl
grammar tests routed through `select(...)` deleted; expr/types/compiler
duplicate-invariant trims. Reinstate coverage lost in the §5 manual pass:
`_anndata.py` 571/600-601 (2-D operand reduced along the query axis) and
`_query.py` 196 (`get_labels` over an absent clause). Coverage is the deletion
guard: no new uncovered lines beyond the three known intentional misses.
