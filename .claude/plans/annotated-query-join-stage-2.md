# Stage 2 — resolver synthesizes/validates the Join from `Column` metadata

Part of the annotated-query-join plan; read `annotated-query-join.md` §0 Orientation and
§1 Decisions first (risks: §12; append the hand-off note to §13 there). Needs: Stage 1.

`elements/_request_parsers.py`: keep table candidate ranking and relational binding as separate
operations. Existing `_check_region_table_keys`, `_get_annotation_target_from_tables`,
`RegionTableMatchOrder`, and related ranking behavior remain byte-for-byte/behavior-for-behavior contracts.
No join-construction ambiguity may affect which candidate table wins.

## 2A. Resolve annotation Columns exactly once
After the winning annotation table is selected, resolve/pin **all annotation-side Columns anywhere in the
query expression tree**, not just projections: direct projections, Alias inputs, Where leaves, nested
Logical nodes, and Agg inputs used by predicates. Each resolved table-side Column carries the relationship
metadata the resolver already owns/plans to own:
- `table_name=<winning table>`;
- `instance_key=<table instance key used for spatial alignment>`;
- `region=<usable table region-key field>` when the relation supplies one, else `None`;
- existing axis/locator metadata unchanged;
- a tuple `instance_key=(region, instance)` on a table-side Column (verified 2026-08-21: the pair
  spelling the AnnData engine labels as a MultiIndex — `TestInstanceKeyIndex`) is normalized here to
  `region=pair[0]`, `instance_key=pair[1]`. A simultaneously supplied disagreeing `region` raises,
  mirroring the Column alias-agreement pattern (`KEY_CONFLICT`). After binding, every table-side
  `instance_key` in the annotation relation is a scalar and `join.right.field` is that scalar.
  Direct table reads outside an annotation relation keep the engine's MultiIndex labeling unchanged.

The spatial `element_id` is already known outside the query and is not stored in Join. `Column.region` is the
name/locator of the right-hand table field whose value may be restricted to that element id.

## 2B. Synthesize the common annotation Join
If table-side Columns exist, validate that v1 can represent them as one annotation relation:
- same table and axis;
- same non-null `instance_key`;
- compatible `region` locator (normally the same field or all absent).

Let `right_key` be that resolved instance key. Use the resolver's existing instance-key/data-index matching
logic to identify the corresponding key on the current SpatialFrame **after the winning table is known**.
Then synthesize:
```python
right = Column(
    field=right_key,
    instance_key=right_key,
    region=resolved_region,
    table_name=table_name,
)
left = Column(field=<matching SpatialFrame index level or column>)
join = Join(left=left, right=right, how=<user policy or INNER>)
```
For the usual shapes case, `left.field == right.field == "cell_id"` and the left key is the shape index. For
points, the matching left key may be an ordinary frame column. This is not a special case downstream: Join
explicitly records which left key maps to the annotation relation's instance key.

Core resolved invariant:
```python
for column in table_side_columns:
    assert column.instance_key == join.right.field
    assert column.table_name == join.right.table_name
```
The table-side Columns and `join.right` must also resolve on the same axis and compatible region relation.
This invariant belongs to the resolver; the coordinator must never use `with_columns(... instance_key=...)`
to repair it.

A table-only Where with no table projection still synthesizes the same Join because its leaf Column carries
the relationship. Likewise a mixed frame projection + table predicate binds a Join.

## 2C. Resolve/validate an explicit Join
If the user supplied `Join(left=..., right=..., how=...)`, treat it as an override of the **key mapping**, not
as a second source of annotation-table metadata:
- resolve/pin the right Column through the same annotation resolver used for projected/predicate Columns;
- `right.region` and/or the other resolved table-side Columns identify the annotating table when
  `right.table_name` was omitted;
- validate right table/axis/region compatibility with every table-side Column;
- validate every table-side Column has `column.instance_key == right.field`;
- validate `left.field` exists as a SpatialFrame index level or column;
- differently named keys are valid in v1, e.g. `left.field == "alternative"`, `right.field == "cell_id"`;
- if explicit Join is the only relational expression, its right Column must itself provide enough locator
  information (region and/or pinned table metadata) to resolve exactly one annotating table.

Do not infer multiple Joins. If table-side Columns require different tables, axes, instance keys, or
incompatible region locators, raise a clear v1 unsupported/multiple-relations error rather than choosing one.
`_validate_table_name_consistency` includes `queries.join.right.table_name` when set.

## 2D. Attachment outcome when relation policy cannot bind (Ben, 2026-08-21)
`how=`/`join=` carried by a query that never binds an annotation relation on a candidate element means
the query does not attach there: `mark_query_attached` is never called for that element, so the
existing `ResolvedValidator.validate_queries` (`elements/_request_set.py:497-526`) raises its
unresolved-queries error at the end of resolution. No new coordinator error path is needed for this
case. Post-resolution invariant: nothing exits the resolver attached with `Join.is_bound` false.
Join-bearing queries never attach to table-element candidates — a relational Join only makes sense on
a spatial element annotated by a table; a user passing a joined query to the table-only surface
(`TablesHandler`, direct `Query.execute` on a table) raises, with the Stage-1 engine refusal as the
backstop.

Tests:
- existing resolver ranking rows unchanged;
- implicit projected annotation Column synthesizes left/right Join Columns;
- table-only Where synthesizes Join;
- mixed frame projection + table Where synthesizes Join;
- user `how` survives inferred binding;
- element-held-only query does not invent a relation;
- explicit differently named left/right mapping resolves and survives;
- explicit right Column is pinned by normal annotation resolution;
- projection/predicate `instance_key` disagreeing with explicit `join.right.field` raises;
- incompatible table-side instance keys/relations raise as multiple relations;
- join ambiguity cannot alter candidate-table ranking (winner chosen first, binding error second);
- table-name consistency checks Join.right;
- tuple `instance_key=(region, instance)` normalizes to `region` + scalar `instance_key` at binding;
  a disagreeing explicit `region` raises; the bound `join.right.field` is the scalar instance key;
- relation policy that never binds (`how=` with no table-side relation) leaves the query unattached and
  `ResolvedValidator.validate_queries` raises the existing unresolved-queries error;
- a join-bearing query never attaches to a table-element candidate; the table-only surface raises on it.

Verify: elements + handlers + query suites; ruff/pylint touched files.

Hand-off: after `resolve_elements`, ordinary annotation Columns have produced a fully bound Join mapping the
SpatialFrame key (`join.left`) to the annotation relation's instance key (`join.right`). Explicit Join is only
an escape hatch for a mapping inference cannot express. The resolver owns the alignment invariant.
