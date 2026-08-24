# Stage 2 — resolver synthesizes/validates the Join from `Column` metadata

Part of the annotated-query-join plan; read `annotated-query-join.md` §0 Orientation and
§1 Decisions first (risks: §12; append the hand-off note to §13 there). Needs: Stage 1.
Revised 2026-08-21 (Ben): the "byte-for-byte" freeze on the ranking code is withdrawn; the key
sources for implicit vs explicit joins are fixed (index decisions 21–22); binding flow, match
record, and task breakdown added. The Column region field is `region_key` (Ben, 2026-08-21).

Files: `elements/_request_parsers.py` (`_AnnotationParser`, `_validate_table_name_consistency`),
`elements/_request_set.py` (`ElementCandidate.is_table_valid`),
`logging/exceptions/_element_lookup.py` (+ `__init__`): one `AnnotationKeyError(SidusValueError)` with
message variants (ambiguous shared keys, left key missing, instance-key conflict, region-key conflict)
mirroring `DirectTableDtypeMismatchError` (ruling 2026-08-21: one class, not ad-hoc strings),
`tests/tools/elements/test__request_parsers.py` (+ `test__request_set.py` / `test__resolver.py`
where a behavior is owned there). No query-module source changes: anything missing from the
Stage-1 IR/facade is a Stage-1 follow-up, never a resolver workaround.

## 2A. Key sources (Ben, 2026-08-21 — decision 21)

| Case | table-side key = `join.right.field` | element-side key = `join.left.field` | `region_key` on `join.right` |
|---|---|---|---|
| **Implicit** — no `join`, or policy-only `Join(how=...)` | the table's `instance_key` from `get_table_keys(adata)` (the shared index name for the `*_TABLE_KEYS` tiers) | found by the **existing** lookup (`_check_region_table_keys` tiers) against the element's index levels and columns | the table's `region_key` when `element_id in regions`, else `None` |
| **Explicit** — `Join(left=Column(L), right=Column(R))` | `R = right.field`, as written | `L = left.field`, as written | still the table's `region_key` (same rule); a value the user wrote on `right` must equal it or raise |

The existing instance-key lookup runs **only** when the join carries no key Columns. With
explicit keys the resolver neither infers nor overrides them: it checks `R` exists on the table
(ranking), checks `L` exists on the element (binding), pins `right.table_name`, and stamps the
alignment metadata. The spatial `element_id` stays external context (decision 7); `region_key`
is the *name* of the table column the coordinator later restricts by.

## 2B. Ranking — parameterized by the join, never raising (decision 22)

`_check_region_table_keys(element, table, join=None)` returns a small frozen match record
instead of a bare tier:
```python
@dataclass(frozen=True)
class _AnnotationMatch:
    order: RegionTableMatchOrder
    table_name: str
    left_keys: tuple[str, ...]   # element-side candidates; one except for the *_TABLE_KEYS tiers
    right_keys: tuple[str, ...]  # table-side candidates, aligned with left_keys
    region_key: str | None       # the table's region key when element_id in regions, else None
```
- **Implicit:** tiers exactly as today (`REGION`, `REGION_DATA_INDEX`, `REGION_TABLE_KEYS`,
  `INSTANCE`, `INSTANCE_DATA_INDEX`, `INSTANCE_TABLE_KEYS`). Keys per tier: `instance_key` on both
  sides for `REGION`/`INSTANCE` (index level) and `*_DATA_INDEX` (element column); for the
  `*_TABLE_KEYS` tiers both sides are the shared name(s)
  `sorted(set(data_index) & set(table_keys))` — all recorded; more than one is an ambiguity the
  binding step raises on, never ranking.
- **Explicit:** a table matches when `R` is among its obs keys (`_get_index_name(adata.obs)` +
  `adata.obs.columns`): `REGION` when `element_id in regions`, else `INSTANCE`; otherwise `None`.
  `L` is not checked here — it is the same for every candidate table, so it cannot rank; a missing
  `L` is a binding error with a clear message, not an "unresolved query".
- `_get_annotation_target_from_tables(element, probe, join)` keeps its shape: `is_table_valid` gate
  → rank → `min` tier → several winners raise `AnnotationTableLookupError` → return the winning
  `_AnnotationMatch` or `None`. Winner first, binding second (§12.13).
- The implicit path's **behavior** is pinned by the existing `TestAnnotatedParser` rows and must
  not change; the code may.

## 2C. Binding in `_parse_queries`

```
query, idx     = candidate.get_query_config_with_source()         # unchanged
join           = query.join                                        # None | policy-only | explicit
explicit       = join is not None and join.left is not None and join.right is not None
data_columns   = query.walk_query(expr_type=Column)                # Stage 1: data clauses only
if no data column names a field and not explicit: return element   # the existing guard, kept
not_in_element = _split_direct_element_matches(element, query)     # data columns the element lacks
table_side     = not_in_element + ((join.right,) if explicit else ())
if not table_side:
    if join is None: element.query = query; attach; return           # element-held only, as today
    return element                                                   # policy cannot bind (§2D)
match = _get_annotation_target_from_tables(element, Query(column=list(table_side)), join)
if match is None: return element                                     # unattached (§2D)
L, R, region = _resolve_keys(match, join)   # raises: ambiguous shared keys; L not an element index
                                            # level or column; explicit region_key != match.region_key
element.query = (
    query.with_columns(not_in_element, table_name=T, instance_key=R, region_key=region)
         .with_join(Join(left=<left Column>, right=<right Column>, how=join.how if join else INNER))
)
candidate.mark_query_attached(idx, element.query)
```
- Implicit: `left = Column(field=L)`; `right = Column(field=R, instance_key=R, region_key=region,
  table_name=T)`. Explicit: keep the user's `left` as written; `right` is the user's Column updated
  with `instance_key=R`, `region_key=region`, and `table_name=T`.
- Before stamping, normalize and validate what the user already wrote on the table-side data
  Columns: a tuple `instance_key=(region, instance)` becomes `region_key` + scalar `instance_key`
  (decision 19); a pre-set scalar `instance_key != R`, or a pre-set `region_key` that disagrees
  with the derived one, raises (mirror the `Column.KEY_CONFLICT` alias-agreement pattern). The
  resolver establishes the invariant and never repairs a disagreement silently:
  ```python
  for column in table_side_data_columns:
      assert column.instance_key == join.right.field
      assert column.table_name == join.right.table_name
  ```
- A table-only `Where` with no table projection binds the same Join (its leaf Column is in
  `not_in_element`); a mixed frame projection + table predicate does too.
- `_validate_table_name_consistency(query)` also includes `query.join.right.table_name` when set
  (Stage 1's `walk_query()` no longer yields join keys, so add it explicitly).
- `ElementCandidate.is_table_valid(query, element_id, table)` returns `False` when
  `query.join is not None` and `table` is an AnnData: a relational join only makes sense on a
  spatial element annotated by a table, so join-bearing queries never attach to table-element
  candidates (decision 20). The probe queries built in `_get_annotation_target_from_tables` carry
  no join and are unaffected.
- Do not infer multiple Joins. Table-side Columns requiring different tables already raise
  `InvalidTableNameConsistencyError`; different pre-set instance keys raise a clear v1
  multiple-relations error rather than choosing one.

## 2D. Attachment outcome when relation policy cannot bind (Ben, 2026-08-21) — unchanged

`how=`/`join=` carried by a query that never binds an annotation relation on a candidate element
means the query does not attach there: `mark_query_attached` is never called, so the existing
`ResolvedValidator.validate_queries` (`elements/_request_set.py:497-526`) raises its
unresolved-queries error at the end of resolution. No new coordinator error path is needed.
Post-resolution invariant: nothing exits the resolver attached with `Join.is_bound` false. On the
table-only surface (`TablesHandler`, direct table `Query.execute`) a joined query raises through
the Stage-1 engine refusal (`BaseQueryCompiler.refuse_join`).

## Tests (`tests/tools/elements/test__request_parsers.py` unless noted)

- existing `TestAnnotatedParser` rows unchanged (implicit ranking behavior);
- implicit projected annotation Column synthesizes `left`/`right`: shapes `cell_id`/`cell_id`
  (the polygon index is named `cell_id`, `tests/_factories.py::create_polygons`); points
  `instance_id`/`instance_id` (a column — `mock_sdata_points_table`);
- a `*_TABLE_KEYS` tier synthesizes the shared index name on both sides
  (`test_should_index_key_only_match_when_available` extended); two shared names raise at binding;
- table-only `Where` synthesizes the Join; mixed frame projection + table predicate too;
- user `how` survives inferred binding; absent `how` binds `INNER`;
- element-held-only query does not invent a relation; policy-only `how=` with nothing table-side
  leaves the query unattached and `ResolvedValidator` raises (own it in `test__request_set.py` /
  `test__resolver.py` per the layering rule);
- explicit differently named mapping (`left="alternative"` on the element, `right="cell_id"`)
  ranks by `R`, binds, and survives; an explicit right Column is pinned by normal resolution;
- explicit `L` missing from the element raises at binding, after the winner is chosen;
- an explicit `region_key` disagreeing with the table's region key raises; an `INSTANCE`-tier
  winner binds region `None`;
- projection/predicate `instance_key` disagreeing with `join.right.field` raises; tuple
  `instance_key=(region, instance)` normalizes at binding;
- join ambiguity cannot alter ranking (winner chosen first, binding error second);
- table-name consistency includes `join.right`;
- a join-bearing query never attaches to a table-element candidate (`is_table_valid` → `False`;
  `test__request_set.py`).

Verify: `uv run pytest tests/tools/elements tests/tools/handlers tests/tools/query -q`; ruff/pylint
on the touched files.

## Task breakdown (execution order; one commit per task on the stage worktree)

1. **Match record + ranking** — `_AnnotationMatch`; `_check_region_table_keys(..., join=None)`;
   `_get_annotation_target_from_tables` returning the record; existing rows stay green; explicit-key
   ranking tests.
2. **Binding** — the `_parse_queries` flow above: `_resolve_keys`, tuple normalization and
   agreement checks, `with_columns` + `with_join` synthesis; implicit and explicit binding tests.
3. **Guards** — `_validate_table_name_consistency` includes `join.right`; `is_table_valid` refuses
   join-bearing queries on AnnData; attachment-failure tests.
4. **Verify and hand off** — suites above, lint, §13 hand-off note.

Hand-off: after `resolve_elements`, ordinary annotation Columns have produced a fully bound Join
mapping the SpatialFrame key (`join.left`) to the annotation relation's key (`join.right`);
explicit Join is only an escape hatch for a mapping inference cannot express; the resolver owns
the alignment invariant; the ranking code is parameterized by the join and never raises.
