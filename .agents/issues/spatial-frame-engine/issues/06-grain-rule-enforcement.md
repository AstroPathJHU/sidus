# Grain rule enforcement

Type: grilling
Status: claimed
Blocked by: 04, 10

## Question

The seed spec requires the table-side result to carry at most one row per join key
after region/sample restrictions. Decide:

- Enforcement point: resolver (static, when inferable), coordinator (runtime), or
  engine — and whether both a static and a runtime check exist.
- Failure mode: raise with guidance to aggregate explicitly (consistent with
  ADR-0004's explicit-reduction philosophy), never silent dedup or implicit
  aggregation?
- How an aggregation that changes grain "exposes that new output key" (spec wording) —
  where that output-grain metadata lives and how the check reads it.

Note (from [Coordinator interface](04-coordinator-interface.md), 2026-08-25): every
plan shape now goes through one merge path — including the where-only semi-join case,
where the coordinator projects the join-key column as the sole annotation-side
projection — so duplicate keys on the annotation side concretely mean row
multiplication in the merged frame. The coordinator already validates that the
annotation result's index is labeled by `right_on` (V1 invariant:
`right_on` equals the output's label key; `instance_key` is never overwritten), which
gives this ticket a natural runtime checkpoint to hang uniqueness enforcement on.

Note (from [Resolver join synthesis seam](05-resolver-join-synthesis.md), 2026-10-06):
the resolver stamps `table_name` only and never writes `Column.instance_key`; grain is
re-read from the table at execution (ADR 0007). The "where output-grain metadata lives"
bullet therefore depends on [Engine output labeling by binding key](10-engine-output-labeling.md),
which this ticket is now blocked by.

Note (from [Handler conversion contract](07-handler-conversion-contract.md), 2026-10-06):
frame-side duplicate keys are **allowed** (many points per `instance_id` annotated by a
per-cell table is the motivating case), so uniqueness is a table-side rule only, and the
expected merge shape is many-to-one. The handler always passes `element.sampleid`, so a
merged project table is sample-restricted before the check runs.

Note (from [Dask merge execution strategy](09-dask-merge-execution-strategy.md),
2026-10-06; ADR 0008): on dask input the frame side is never computed, so grain
enforcement and the ADR 0007 row-compatibility checks may read annotation-side values
and frame-side metadata only. The engine's merge promotes `other`'s index to column(s)
and uses the former index name(s) as `right_on`, so the annotation container must still
arrive index-labeled by `right_on` (the ticket 04 invariant).

Note (from [Engine output labeling by binding key](10-engine-output-labeling.md),
2026-10-06; ADR 0009): correcting the previous note — the annotation relation arrives
with `right_on` as **column(s)**, never index-labeled; the engine labels nothing. The
uniqueness rule is a check on the binding (`right_on` column values of the annotation
relation after sample/region restriction), annotation-side only. Grain is read live by
the coordinator via `get_table_keys(table).instance_key`, which also verifies any user
`Column.instance_key` assertion (a `QueryCoordinationError` case); use the declared grain
in the failure message ("grained by `spot_id`, bound on `cell_id`; aggregate to
`cell_id`"). No V1 re-graining exists (`groupby` refused by both engines), so "where
output-grain metadata lives" is answered: nowhere on the plan; a future `groupby`
declares it. This ticket is left with enforcement point and failure mode.
