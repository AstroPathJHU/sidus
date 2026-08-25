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
