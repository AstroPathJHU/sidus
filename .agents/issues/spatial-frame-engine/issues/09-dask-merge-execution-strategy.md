# Dask merge execution strategy

Type: grilling
Status: claimed
Blocked by: 04

## Question

How does `SpatialFrameEngine.merge` execute against dask frames at 100M-cell scale?
The frame engine interface fixes the constraints — column-wise merges, index labeling
without global shuffles, results lazy for dask input — and this ticket decides the
execution strategy under them:

- Shuffle vs broadcast joins when the annotation side is in-memory (AnnData-derived)
  versus large; partition/divisions assumptions on the frame side.
- What the coordinator materializes when crossing engines (mask labels, key columns)
  and what stays lazy end to end.
- Where the guarantees are stated in the spec, and what the implementation tickets
  must verify (probe or benchmark, per `fixture-backed-probe-runs`).

Note (from [Coordinator interface](04-coordinator-interface.md), 2026-08-25): the
capability is now `merge(other, on, how, data=None)` — the coordinator passes the
filtered frame sub-plan result as `data`, so the dask strategy must handle merging
onto a lazily filtered frame, not only the engine's raw frame. The coordinator's
annotation-read pushdown (an `isin` `Where` rewrite from frame key values) is
**skipped for dask frames** to preserve the laziness guarantee; whether a lazy
pushdown variant is worth having is this ticket's call.

Note (from [Handler conversion contract](07-handler-conversion-contract.md), 2026-10-06):
the annotated dask path is in scope with the handler contract fixed — the merged result
is a lazy dask frame, the handler never computes, `_reset_index` stays lazy, and row
order is unspecified (partition order preserved where the strategy allows). The
strategy must support many-to-one merges (frame-side duplicate keys) onto a lazily
filtered `data`, and must surface both key columns when `left_on` ≠ `right_on`.
