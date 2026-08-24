# Stage 4A — coordinator + shapes/GeoDataFrame path

Part of the annotated-query-join plan; read `annotated-query-join.md` §0 Orientation and
§1 Decisions first (risks: §12; append the hand-off note to §13 there). Needs: Stages 1, 2, 3.
Revised 2026-08-21: the `_SplitPlan` dataclass is gone (Ben: no special type for the split); §"Plan
split" explores the options and recommends one. Restructured for clarity at the same time; other
requirements unchanged. **Status: plan only — not launched; Ben reviews the split design first.**

## Goal

Replace the legacy second-resolver/hand-alignment path in `handlers/_annotated.py` with a
coordinator over the AnnData and SpatialFrame engines: split the resolved mixed plan by side, run
each half on its engine, and join the results on the resolved `Join` keys — shapes/GeoDataFrame
first (points/dask is Stage 4B). Drop the `TablesHandler`/`get_table_keys` dependencies from this
path.

## Scope

In: `handlers/_annotated.py` (`AnnotatedHandler`, `ShapesHandler` unchanged in contract);
`tools/query/_utils.py` (the backend-neutral split helper, see below) + `tests/tools/query/test__utils.py`;
`tests/tools/handlers/test__annotated.py`. Out: points/dask (4B); any resolver change; any IR change
beyond the helper; cross-side OR/NOT (v2 mask algebra, §11).

The coordinator receives a **fully resolved** relation. It may validate resolver invariants
defensively, but must never rewrite `Column.instance_key`, `Column.region_key`, `Column.table_name`,
or the Join key Columns.

## Plan split — options explored (2026-08-21) and recommendation

What the coordinator needs after the split: (1) the table-side sub-plan — projections and
predicates whose Columns carry `table_name == join.right.table_name` — to run on
`sdata[table_name]`; (2) the frame-side sub-plan — Columns the element holds, `table_name is None`
— to run on the SpatialFrame; (3) whether a *user* table predicate exists (it forces inner
semantics, decision 6); (4) a loud failure for a predicate that mixes sides under OR/NOT (decision
11 — v1 AND-split only). The earlier draft carried a third `residual` slot for v2 mask algebra; v1
never fills it, so it is YAGNI and is dropped.

**A. Two ordinary `Select`s from a backend-neutral split (recommended).** A free function beside
`walk`/`walk_filtered` in `tools/query/_utils.py`:
```python
def partition_select(select: Select, inside: Callable[[Column], bool]) -> tuple[Select, Select]:
    """Split one plan into the part whose Columns satisfy ``inside`` and the rest.

    Projections and grouping entries go whole to the side their Columns belong to; the filter is
    flattened across nested top-level ``and`` nodes and each conjunct goes to its side, re-joined
    with ``Logical.safe_join``. Both results carry ``join=None``. An entry or conjunct whose
    Columns fall on both sides raises ``NotImplementedError`` (``MIXED_SIDE``) -- combining
    sides under ``or``/``not`` needs mask algebra the engines do not have.
    """
```
The coordinator calls `table_plan, frame_plan = partition_select(select, lambda c: c.table_name == T)`.
Why: no new type — `Select` already *is* "projection + filter + grouping", and `Select()` already
means "nothing" (the SpatialFrame engine returns the frame for an empty plan; an empty table plan
is skipped). "Is there a user table predicate" is `table_plan.where is not None`. Both halves are
`join=None` by construction, which makes the coordinator invariant structural instead of asserted.
The split is a pure IR transform, so it is unit-tested in `test__utils.py` with no SpatialData, and
a future engine (SQL) reuses it unchanged. `groupby` needs no special case here: entries split by
side and both engines already refuse grouping.

**B. Group by `table_name` into `dict[str | None, Select]`.** Same flattening, keyed by each
Column's `table_name` (`None` = frame). Generalizes to several relations without a type; the v1
coordinator would `pop(None)` and require exactly one remaining key. Rejected for v1: it speculates
about multiple relations the resolver forbids today (decision 16) and reads less clearly than two
named halves; it is the one-line generalization of A when v2 needs it (group by key instead of by a
boolean).

**C. Let the engines classify.** Add `accepts(column) -> bool` to the engine protocol and split
with `partition_select(select, engine.accepts)` (AnnData: `get_query_keys(...) is not None`;
SpatialFrame: field in columns/index). Rejected: it re-derives what the resolver already pinned on
`Column.table_name` (decision 2) and grows the protocol for no v1 gain.

`_flatten_and`/`_sides` from the earlier draft fold into `partition_select`. The remaining
handler-private helpers keep their natural owner, `AnnotatedHandler`:
`_normalize_table_join_index(result, right)`, `_restore_attrs(source, out)`,
`_check_projection_collisions(frame, labels, join)`, plus `_table_result`, `_spatial_frame_result`,
`_merge`, and the existing `get_annotated_table` entry point.

**Coordinator invariant:** the resolved top-level Select may carry the relational Join; every Select
sent to an engine comes out of `partition_select` with `join=None`. Engine tests in Stages 1/3
guarantee a leaked joined plan fails loudly.

## Coordinator flow — `get_annotated_table`

existing bbox filtering → `partition_select` (mixed-side OR/NOT raises here, v1) → frame result →
table result → relational merge → `_reset_index`. Region/sample restrictions never force inner
semantics; a USER table predicate (`table_plan.where is not None`) does.

### `_table_result(table_plan, join, element)`
1. Require `join.is_bound`; `right = join.right`, `table_name = right.table_name`,
   `table = self.sdata[table_name]`. Table-side work without a fully bound Join raises.
2. Defensively validate every table-side Column resolves to this same relation and has
   `column.instance_key == right.field`. A mismatch is a resolver/IR error; do not stamp a key.
3. Guard that the unchanged AnnData engine can label/project using `right.field`; an obs-index-only
   key remains a v1 `NotImplementedError` (§12.2).
4. Add the relationship restriction
   `Where(Column(field=right.region_key, table_name=table_name), value=element.element_id)` when
   `right.region_key` is set — relationship restriction, not user WHERE semantics. Apply the loose
   sample restriction through `query.execute(table, sampleid=element.sampleid)` (Stage 3).
5. Requested table projections are already instance-labeled (`instance_key == right.field`). For a
   table-where-only plan, temporarily project
   `Column(field=right.field, instance_key=right.field, region_key=right.region_key, table_name=table_name)`
   so the result is key-labeled.
6. Execute the join-free table plan; require a pandas Series/DataFrame keyed by `right.field`;
   scalar/non-joinable outputs raise a v1 `NotImplementedError`.
7. `_normalize_table_join_index`: drop NA keys first; then cast a `CategoricalIndex` to its category
   dtype; verify the expected key name/alignment; reject non-unique right keys (§12.6); remove only a
   temporary key column added solely to carry the index.

### `_spatial_frame_result(frame_plan, frame)`
Execute only the join-free frame plan on `SpatialFrameEngine(frame)`. Boolean selection and
projection/alias materialization stay lazy where applicable. Never silently skip an alias that
collides with an existing field.

### Collision policy
Annotation outputs may not overwrite existing SpatialFrame columns (including the active geometry /
point coordinate fields). Raise `SidusValueError` and require an explicit non-conflicting alias.

### `_merge(frame, table_result, join, *, user_table_predicate)` for pandas/GeoDataFrame
- `left = join.left`, `right = join.right`.
- Left merge key: the frame index when `left.field` names an index level, else `frame[left.field]`.
- Zero-column table result → membership filter against the normalized right index.
- Otherwise `frame.merge(table_result, left_index=True | left_on=left.field, right_index=True,
  how=<INNER if user_table_predicate else join.how>, sort=False)`.
- Left/right field names may differ; the right result is keyed by `right.field` — no equal-name
  assumption.
- Preserve (and test) the left row order; restore SpatialData transformation attrs after every merge
  (`_restore_attrs`, §0 verified fact 3).

## Tests

`tests/tools/query/test__utils.py` — `partition_select`: frame-only, table-only, mixed
projections; nested top-level AND flattened and re-joined per side; a mixed-side conjunct under OR
or NOT raises `MIXED_SIDE`; both halves carry `join=None`; `groupby` entries split by side; empty
plan → two empty plans.

`tests/tools/handlers/test__annotated.py` — existing coverage plus:
- inferred and explicit Join yielding the same mapping produce equivalent sub-plans/results;
- explicit differently named mapping (`left="alternative"`, `right="cell_id"`) joins correctly;
- resolver invariant mismatch (`projection.instance_key != join.right.field`) raises instead of being
  repaired;
- region restriction comes from `join.right.region_key` + `element_id`, not a Join-specific field;
- a user table predicate forces inner semantics under `how="left"`; region/sample restriction does not;
- NA/categorical key normalization, duplicate right keys, collision safety, attrs, left row order;
- a mixed-side OR/NOT predicate raises at the split, before any engine runs.

## Verify

handlers + elements + query + spatial plotting suites; ruff/pylint on the touched files.

## Task breakdown (execution order; one commit per task)

1. **Split helper** — `partition_select` + `MIXED_SIDE` in `tools/query/_utils.py`; `test__utils.py`.
2. **Table side** — `_table_result` + `_normalize_table_join_index`; handler tests for the table
   half (restriction, labeling, normalization, invariant check).
3. **Frame side + merge** — `_spatial_frame_result`, `_check_projection_collisions`, `_merge`,
   `_restore_attrs`; `get_annotated_table` rewired; drop the `TablesHandler`/`get_table_keys` imports
   from this path; remaining handler tests.
4. **Verify and hand off** — suites above, lint, §13 note.

## Hand-off

Shapes/GeoDataFrame joins are live; the coordinator consumes resolved Column relationship metadata
and `Join.left/right` without mutation; engines see only join-free plans produced by
`partition_select`; normalization/attrs/collision handling are centralized. Points/dask remains
Stage 4B.
