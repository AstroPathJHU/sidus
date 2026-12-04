# Relations carry their binding key as a field; engines label nothing

A query engine returns a relation and nothing more: no index labeled by a join key, no
"labeled container" hook. The coordinator projects the binding key into every
annotation sub-plan it executes, so the annotation relation carries `right_on` as
column(s), and the spatial frame engine merges column-to-column through
`merge(other, left_on, right_on, how, data=None)`. `Column.instance_key` stays the
user's grain assertion, verified by the resolver and again by the coordinator against
the live table; the compiled artifact's `instance_key` tracks output grain through
reductions but is read by nothing.

Chosen because the AnnData engine's only labeling hook was `instance_key`, which is
grain, not binding; the two coincide on the common annotation match and diverge on a
shared-name match (`right_on="cell_id"` on a `spot_id`-grained table), where labeling
by grain hands the merge the wrong key. The frame side was already column-keyed (the
filtered frame merges on `left_on`), the where-only semi-join already projected the key
as a column, and the handler contract keeps both key columns when the names differ,
which pandas gives for free on a column merge and costs engine work on an index merge.
Retiring the hook removes a concept instead of re-plumbing it.

Rejected: a `select_data(expr, on=...)` label-by-request parameter (keeps index
labeling; the where-only sub-plan then carries the key as both index and values and
collides in the merge); an execution-time IR rewrite stamping `instance_key=right_on`
(a binding written into a grain field, overriding a user assertion); keeping the
index-labeled handoff and having the coordinator `set_index` a column the engine would
immediately `reset_index` (Ben, 2026-10-06).
