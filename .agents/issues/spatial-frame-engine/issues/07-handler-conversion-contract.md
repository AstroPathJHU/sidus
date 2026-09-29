# Handler conversion contract

Type: grilling
Status: open
Blocked by: 03, 04

## Question

What do `AnnotatedHandler` / `ShapesHandler` / `PointsHandler` look like after the
conversion?

- Which methods survive as thin wrappers over the coordinator (`get_annotated_table`
  delegating to coordinator execution) and which disappear
  (`_query_anno_table_where`, `get_table_annotation`).
- The behavior contract against the probe baseline: `inner` default reproduces today's
  assign-then-dropna output; `left` opt-in; index and row-order guarantees.
- The handler-to-engine handoff: who constructs engines (per element? cached?), and
  where bbox filtering (still handler-side) sits in the pipeline relative to
  engine-side predicates.

Update from [Probe current annotation behavior](03-probe-current-annotation-behavior.md)
(resolved): the baseline is **pandas-only** — the dask points path fails before the
join whenever a table resolves, so "reproduces today's assign-then-dropna output"
binds only the GeoDataFrame path, including its quirks (matched-but-NaN rows drop,
table-side duplicate keys last-write-win, annotation-side duplicates raise,
int→float label coercion, annotation row order preserved with the former index kept
as a column). The dask side has no behavior to preserve; this ticket instead decides
the new dask contract — or defers it — under one hard constraint: the table-less
early-return path must stay a lazy dask frame for datashader.

Note (from [Coordinator interface](04-coordinator-interface.md), 2026-08-25): the
handler's call surface is fixed — it constructs the two engines and calls
`QueryCoordinator(frame_engine, table_engine).execute(plan, sampleid=None)`, the
uniform entry for join-free and joined plans, receiving the merged spatial frame.
This ticket owns what wraps that call: engine construction policy (per element?
cached?), bbox ordering relative to `execute` (bbox filtering feeds the pushdown key
set, so its position has a cost interplay), and the output guarantees the coordinator
deliberately left here — final index, row order, and column naming checked against
the probe baseline, including the join-key column the where-only path now surfaces
and the `select_data` `mask=` parameter removal the conversion completes.
