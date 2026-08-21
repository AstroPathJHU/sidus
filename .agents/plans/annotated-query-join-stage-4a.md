# Stage 4A — coordinator + shapes/GeoDataFrame path

Part of the annotated-query-join plan; read `annotated-query-join.md` §0 Orientation and
§1 Decisions first (risks: §12; append the hand-off note to §13 there). Needs: Stages 1, 2, 3.

`handlers/_annotated.py`: replace the legacy second-resolver/hand-alignment path with a coordinator over
the AnnData and SpatialFrame engines. Drop `TablesHandler`/`get_table_keys` dependencies from this path.

The coordinator receives a **fully resolved** relation. It may validate resolver invariants defensively, but
must never rewrite `Column.instance_key`, `Column.region`, `Column.table_name`, or the Join key Columns.

Seams (v2-ready):
```python
@dataclass(frozen=True)
class _SplitPlan:
    table: Select | None
    spatial_frame: Select | None
    residual: Predicate | None


def _flatten_and(pred) -> tuple[Predicate, ...]: ...
def _sides(node, table_name) -> frozenset[str]: ...
def _normalize_table_join_index(result: pd.DataFrame, right: Column) -> pd.DataFrame: ...
def _restore_attrs(source, out): ...
def _check_projection_collisions(frame, labels, join: Join) -> None: ...
```
`AnnotatedHandler` owns `_split_plan`, `_table_result`, `_spatial_frame_result`, `_merge`, and the existing
`get_annotated_table` entry point.

**Coordinator invariant:** the resolved top-level Select may carry the relational Join; every Select sent to
an engine is freshly constructed with `joins=()`. Assert this in the split/execution seam. Engine tests in
Stages 1/3 guarantee a leaked joined plan fails loudly.

`_split_plan`:
- groupby → v1 `NotImplementedError`;
- derive `table_name = join.right.table_name` for a bound relation;
- partition projections/predicates by resolved `Column.table_name` (table vs SpatialFrame); flatten only
  top-level AND; mixed-side OR/NOT becomes residual;
- table-side work without a fully bound Join raises;
- both returned engine plans are join-free.

`_table_result`:
1. Require `join.is_bound`; set `right = join.right`, `table_name = right.table_name`, and
   `table = self.sdata[table_name]`.
2. Defensively validate every table-side Column resolves to this same relation and has
   `column.instance_key == right.field`. Mismatch is a resolver/IR error; do not stamp a key.
3. Guard that the unchanged AnnData engine can label/project using `right.field`; unsupported obs-index-only
   keys remain a v1 `NotImplementedError`.
4. Add relationship restriction
   `Where(Column(field=right.region, table_name=table_name), value=element.element_id)` when `right.region`
   exists/is usable. This is relationship restriction, not user WHERE semantics. Apply loose sample
   restriction through `query.execute(table, sampleid=element.sampleid)`.
5. Requested table projections are already instance-labeled. For a table-where-only query, temporarily
   project `Column(field=right.field, instance_key=right.field, region=right.region,
   table_name=table_name)` so the result is key-labeled.
6. Build/execute a **join-free** table Select. Require a pandas Series/DataFrame keyed by `right.field`;
   scalar/nonjoinable outputs raise v1 `NotImplementedError`.
7. `_normalize_table_join_index`: drop NA keys first; then cast `CategoricalIndex` to category dtype;
   verify expected key name/alignment; reject non-unique right keys; remove only a temporary key value column
   that was added solely to carry the index.

`_spatial_frame_result`: execute only the join-free frame sub-plan. Boolean selection and projection/alias
materialization remain lazy where applicable. Do not silently skip aliases that collide with existing fields.

Collision policy: annotation outputs may not overwrite existing SpatialFrame columns (including active
geometry/point coordinate fields). Raise `SidusValueError` and require an explicit non-conflicting alias.

`_merge` for pandas/GeoDataFrame:
- `left = join.left`, `right = join.right`;
- resolve the left merge key from the frame index when `left.field` names an index level, otherwise from
  `frame[left.field]`;
- zero-column table result → membership filter against the normalized right index;
- otherwise merge the frame against the right-indexed table result with `left_index=True` or
  `left_on=left.field`, `right_index=True`, `how=<INNER if a user table predicate requires post-WHERE
  restriction else join.how>`, `sort=False`;
- left/right field names may differ; the right result is keyed by `right.field`, so no equal-name assumption;
- preserve/test expected left row order; restore SpatialData transformation attrs after every merge.

`get_annotated_table`: existing bbox filtering → resolve/split → reject mixed residual OR/NOT in v1 → frame
result → table result → relational merge → `_reset_index`. Region/sample restrictions do not force inner
semantics; a USER table predicate does.

Tests include the existing/revised Stage-4A coverage plus:
- inferred and explicit Join yielding the same mapping produce equivalent coordinator subplans/results;
- explicit differently named mapping (`left="alternative"`, `right="cell_id"`) joins correctly;
- resolver invariant mismatch (`projection.instance_key != join.right.field`) raises instead of being repaired;
- region restriction comes from `join.right.region` + `element_id`, not a Join-specific region field;
- NA/categorical key normalization, duplicate right keys, collision safety, attrs, and left row order;
- coordinator engine subplans always have `joins == ()`.

Verify: handlers + elements + query + spatial plotting suites; ruff/pylint touched files.

Hand-off: shapes/GeoDataFrame joins are live; coordinator consumes resolved Column relationship metadata and
`Join.left/right` without mutation; engines see only join-free plans; normalization/attrs/collision handling
are centralized. Points/dask remains Stage 4B.
