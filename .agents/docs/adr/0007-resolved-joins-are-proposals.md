# Resolved joins are proposals; execution verifies against live data

The elements resolver completes a `Join` from an annotation match (a table-to-element
estimate built from region membership and shared key names), stamps only `table_name`
on table-side columns, and checks explicit keys only for existence by name. The
coordinator accepts any structurally resolved Join regardless of who built it,
re-reads `get_table_keys` for grain and region at execution, and performs the
value-level checks (row compatibility, grain uniqueness) there.

Chosen because plans can reach execution without the resolver (prebuilt IR, direct
engine use) and data can change between resolution and execution, so execution must
re-validate anyway. A copy of `instance_key`/`region_key` on the plan would be a
second, stale source of truth, and stamping `instance_key` would silently change the
AnnData engine's output labeling for every table-side column.

Rejected: stamping `instance_key` and `region_key` on every table-side column;
completing partial joins inside the coordinator (a second seam). A user-supplied
`Column.instance_key` remains a grain assertion the resolver reads and verifies, never
writes.
