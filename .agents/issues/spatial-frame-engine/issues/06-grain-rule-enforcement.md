# Grain rule enforcement

Type: grilling
Status: open
Blocked by: 04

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
