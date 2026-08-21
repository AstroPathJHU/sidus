# Stage 1 — Column-based relational `Join`, `JoinType`, `how=` / explicit `join=` grammar

Part of the annotated-query-join plan; read `annotated-query-join.md` §0 Orientation and
§1 Decisions first (risks: §12; append the hand-off note to §13 there). Needs: Stage 0 (complete).

`shared/_constants/dataconst.py`: add/keep the query key for `how` and the relational join clause according
 to the current normalizer convention. Do **not** add top-level `left_on`, `right_on`, or `region_key`
 query keys; explicit relationship keys are `Column` expressions inside `Join`.

`tools/query/_types.py` (post-cleanup home of `_ClauseT`/`_SelectClauseT`, so the re-added
`_ClauseT.JOIN` member lands here too):
```python
class JoinType(BaseStrEnum):
    """How a relational Join combines the spatial relation with an annotating relation."""

    INNER = "inner"
    LEFT = "left"
```
`outer`/`right` are not declared in v1.

Use the existing/planned `Column` relationship metadata as the source of truth:
- `Column.field`: value/key field on that Column's own relation;
- `Column.instance_key`: key by which values produced from that relation are instance-aligned;
- `Column.region`: region-key field used with the known spatial element id to identify/restrict the
  annotating relation;
- `Column.table_name`: resolver-pinned container identity.
Decided (Ben, 2026-08-21): no region locator exists on `Column` today (current fields: `field`,
`id_column`, `layer_name`, `table_key`, `table_name`, `dtype`,
`instance_key: str | tuple[str, str] | None`, `namespace`), so this stage adds
`region: str | None` as a first-class Column field, reachable exactly like the other field inputs:
a `QueryCONST`/dataconst key, accepted in raw mapping grammar, forwarded by `dsl.col()`.

Tuple `instance_key` is the `(region, instance_key)` pair — verified 2026-08-21: the AnnData engine
labels such a projection with a `pd.MultiIndex` (`_anndata.py:656-662`;
`backends/test__anndata.py::TestInstanceKeyIndex` — "instance ids repeat across regions, so the
pair is what identifies rows"). Direct table reads keep that labeling unchanged; on the
annotation-join path the resolver normalizes the pair into `region` + scalar `instance_key` at
binding (Stage 2), so `join.right.field` and the alignment invariant stay scalar.

`tools/query/_expr.py`: after the Stage-0 `Logical` rename, add a compact relational node:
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
No `Join.table_name`, `Join.region_key`, string `left_on`/`right_on`, or independent stored `on` field.
`Join(how=...)` is valid unresolved relation policy; the resolver can synthesize its key Columns from an
ordinary annotation Column. Advanced/non-inferable equijoins use explicit keys:
```python
Join(
    left=Column(field="alternative"),
    right=Column(field="cell_id", region="regions"),
    how="left",
)
```
and the resolver pins/validates `right.table_name` using the same annotation-resolution path as projected or
predicate Columns.

`Select`: `joins: tuple[Join, ...] = ()`, normalized to tuple, with at most one join in v1. The traversal
helper `_utils.walk` (a free function since the 2026-08-21 cleanup) already descends into
expression-valued tuple fields, so it walks the Join's left/right Columns too.

`_parser.py` / `_query.py`:
- keep `how=` as the common annotation-join policy. When it accompanies a relation-bearing query and no
  explicit join is supplied, normalize to `Join(how=how)`; Stage 2 supplies keys;
- accept an explicit `join=` (`Join` or raw join grammar) for advanced mapping;
- if both an explicit `join=` and separate `how=` are supplied, reject duplicate policy instead of defining
  precedence;
- do not expose top-level `left_on=`/`right_on=`;
- `Query.join -> Join | None`; `Query.with_join(...)` revalidates through the model and preserves source token;
- a policy-only `Join(how=...)` does not make an otherwise empty query useful because there is no relation to
  resolve; an explicit bound/key-bearing Join may be meaningful with no projection (e.g. inner match-only);
- what happens when relation policy never binds is a resolver concern, not a parser one (Ben, 2026-08-21):
  the IR accepts an unbound Join; `Join.is_bound` is the post-resolution invariant Stage 2's attachment
  validation enforces — a query whose relation cannot bind simply never attaches, and the existing
  `ResolvedValidator.validate_queries` raises its unresolved-queries error (see the Stage 2 file, §2D).

`dsl.py`: `join(left=None, right=None, how="inner") -> Join`; `select(..., how=None, join=None)` and
`query(...)` forward through the same normalizer. Export `Join`, `JoinType`, `join`.

Public facade: keep current `column=`, `where=`, `groupby=`/etc. convenience args. Add/use a full
`Query`/`query=` form as the complete uniform input for explicit Join. Do not force ordinary annotation
queries to construct a Join, and do not add advanced join-key kwargs to every plotting/handler function.
If an entry point accepts `query=` and individual query-clause kwargs, mixed overlapping forms raise through
the existing mixed-input error path.

Compiler behavior: `compile_join` refuses relational joins. More importantly, `compile_select` (preferably
through one shared guard) rejects any non-empty `Select.joins`; a Join can never be silently skipped because
`compile_select` failed to dispatch to the child. The coordinator later builds fresh join-free Selects.

Tests:
- JoinType parsing/unknown values;
- `Join()` / `Join(how="left")` unbound, explicit left/right Columns, `is_bound`, serialization roundtrip;
- one Join allowed, two rejected;
- normal query + `how=` yields unresolved `Join(how=...)` policy;
- explicit join grammar builds Column keys; no top-level string-key grammar;
- explicit differently named left/right fields accepted by IR;
- `Query(root=..., how=...)` / `Query(root=..., join=...)` mixed-input errors;
- full `query=` plus overlapping clause kwargs rejected at entry points supporting both;
- AnnData/base/null compiler direct execution of a Select carrying either unbound or bound relational Join
  raises loudly.

Verify: Stage-0 suite plus elements tests; keep `_expr.py` under the line budget (803 lines after the
2026-08-21 pre-Stage-1 cleanup; pylint `too-many-lines` max is 1000).

Hand-off: `JoinType.{INNER,LEFT}`; `Join(left: Column | None, right: Column | None, how)`; common annotation
queries need no explicit key mapping; differently named/non-inferable keys use two Columns; no duplicate
relation metadata lives on Join; every engine rejects a joined Select directly.
