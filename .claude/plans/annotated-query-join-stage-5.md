# Stage 5 — docs, feature cleanup, full validation

Part of the annotated-query-join plan; read `annotated-query-join.md` §0 Orientation and
§1 Decisions first (risks: §12; append the hand-off note to §13 there). Needs: Stage 4B.

Document the relationship model explicitly:
```text
annotation Column:
    field         -> requested value
    instance_key  -> key on the annotation relation by which its result is instance-aligned
    region_key    -> annotation-table region-key field
    table_name    -> resolver-pinned annotating table

implicit common-case Join:
    resolver finds the SpatialFrame key matching Column.instance_key
    Join.left  = SpatialFrame key Column
    Join.right = annotation key Column(field=instance_key, region_key=..., table_name=...)
    Join.how   = query-level policy

explicit Join:
    user supplies left/right Column mapping when inference is insufficient/differently named
    resolver still pins and validates the right annotation relation
```
Document the core invariant: every table-side Column in the v1 relation has
`column.instance_key == join.right.field` and resolves to the same right table/axis/compatible region. The
coordinator does not stamp `instance_key`. `Column.region_key` plus the externally known element id supplies
the region relationship restriction; no region field lives on `Join`.

Document `how=` as the simple/common annotation-join policy. Advanced differently named keys use
`Join(left=Column(...), right=Column(...))`, not handler-level `left_on=`/`right_on=` kwargs. Keep both public
query surfaces: individual clause kwargs for convenience and full `Query`/`query=` for a uniform explicit
plan. Both normalize to the same IR; overlapping mixed forms raise.

Update `_annotated.py` docstrings, `%{how}s` substitutions and resolver public docs, AGENTS/query module maps,
and query-test conventions. Record engine refusal of relational joins, resolver-synthesized vs explicit Join,
Column-owned alignment/location semantics, SpatialFrameEngine, coordinator, and new test homes. Build nitpicky
Sphinx docs and fix cross-references.

Keep the existing Stage-5 cleanup/backlog items from the prior plan. NA semantic parity is **not** backlog: it
was completed in Stage 3. Keep `mask=` compatibility here; optional removal/deprecation remains Stage 6 and is
not required for the join feature.

Verify: full tests, doctests, lint/format checks, and docs build listed in the repository conventions.

Hand-off: annotation joins are feature-complete and documented; ordinary annotation Columns synthesize joins
from their own instance/region/table metadata, explicit Join supports differently named keys, resolver ranking
is unchanged, direct engine execution fails loudly, and shapes/points preserve their public output contracts.
