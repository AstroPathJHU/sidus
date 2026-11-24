# Resolved joins are proposals; execution verifies against live data

The elements resolver completes a `Join` from an annotation match (a table-to-element
estimate built from region membership and shared key names), stamps only `table_name`
on table-side columns, and checks explicit keys only for existence by name. The
coordinator accepts any structurally resolved Join regardless of who built it,
re-reads `get_table_keys` for grain and region at execution, and performs the
value-level checks (row compatibility, grain uniqueness) there.

Chosen because a plan can reach execution without the resolver, as a raw query passed
to a handler's `query` method, and data can change between resolution and execution, so
execution must re-validate anyway. A copy of `instance_key`/`region_key` on the plan would be a
second, stale source of truth, and stamping `instance_key` would silently change the
AnnData engine's output labeling for every table-side column.

Rejected: stamping `instance_key` and `region_key` on every table-side column;
completing partial joins inside the coordinator (a second seam). A user-supplied
`Column.instance_key` remains a grain assertion the resolver reads and verifies, never
writes.

Amendment (2026-11-24): the rationale first named "prebuilt IR, direct engine use" as
the routes around the resolver. That was broader than meant, and read as a duty to
validate whatever is handed to the coordinator or an engine. The one route kept open is
a raw query passed to a handler's `query` method, as the tables handler's `query` takes
one; the shapes and points handlers do not take one yet. Prebuilt IR given to the public
entry points still passes through the resolver. The coordinator, the query engines, and
the compilers are private. They sit behind the public query surface and owe no input
normalization to a caller that builds one directly. So the coordinator checks what a
plan arriving through a handler can get wrong (the Join's structure, an expression
reading both relations, and the live-data checks above) and does not check its own
construction: that a table engine was given, that the frame engine can merge, or that
every table-side column names the join's table, which the handler establishes before it
builds the coordinator (Ben, 2026-11-24).
