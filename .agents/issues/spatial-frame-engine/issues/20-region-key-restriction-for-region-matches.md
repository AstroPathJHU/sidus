# 20: REGION matches restrict the annotation relation to the element's region

Type: grilling
Status: resolved
Blocked by: None

## Question

A table annotating several regions binds on `instance_key` alone: the annotation
relation is restricted by sample but never by `region_key == element_id`. When two
regions reuse instance ID values, an element's rows are silently annotated with the
other region's labels, and the grain rule only fires when the IDs collide inside the
relation. The baseline before the spatial-frame-engine effort leaks the same way, and
the spec keeps region metadata off the plan, so this needs its own decision.

Repro (from the science review of tickets 17-19, 2026-10-16): a table over
`test_shapes` (cells 1-2) and `other_shapes` (cells 3-4, `total_counts=999`);
`ShapesHandler.get_shape("test_shapes")` gives cells 3-4 the value 999.

Options on the table:

- The resolver adds a table-side `region_key == element_id` conjunct for the REGION match
  classes, with a resolver test and a handler end-to-end test on a two-region table, and
  the spec's Resolver section is amended.
- The restriction lives on the AnnData engine beside `on_sampleid`, as a region
  restriction the coordinator passes through.
- Leave the binding as it is and document that a multi-region table must carry
  region-unique instance IDs.

Spec: Implementation Decisions → Resolver join synthesis; ADR 0007 and 0010.

## Comments

Round 1 (2026-10-16), settled with Ben:

- The element's region narrows the annotation relation, and the restriction lives on
  the AnnData engine beside the sample restriction: applied only when the table carries
  a region key and the element id is among its regions, skipped when the plan already
  filters the region column, read live from the table's attrs. The coordinator receives
  the region from the handler the way it receives the sample; the frame engine's
  counterpart passes through; the Join and the plan stay free of region metadata.
- This map amends the landed spec in place (Coordinator, AnnData engine, Handler
  conversion, Grain rule) with an amendment note on ADR 0010, and opens one build
  ticket, 21.
- Facts the decision rests on: no sidus loader builds a multi-region table within a
  sample (merged tables are one region per sample, covered by the sample restriction),
  so the gap is reachable from user-built tables, which spatialdata permits. Two
  scenarios: disjoint ids across regions overlapping the element's own ids annotate
  silently from the wrong region; reused ids across regions raise a false grain
  violation.

Round 2 (2026-10-16), settled with Ben:

- A sibling hook, `on_region(expr, region=None)`, on the engine protocol: the mirror of
  `on_sampleid` on the AnnData engine, a pass-through on the frame engine; the
  coordinator's annotation sequence is sample, then region, then select; `execute`
  gains `region=None`, which the handler always passes as the element id.
- The restriction stands down when the table carries no region key, when the element is
  not among the table's regions (every INSTANCE and EXPLICIT match), or when the plan
  already filters the region column, a different region included; membership decides,
  never the match class.
- The grain message's restriction clause names exactly what the engine applied: sample,
  region, both, or none; a user-constrained column counts as none.
- ADR 0010 is amended in place; the glossary's Annotation relation and Grain rule
  entries already carry the sample-and-region derivation.
- Ticket 21 tests three seams for their own deltas: the AnnData engine (applies, and the
  three stand-down cases), the coordinator (restriction before the grain check, the
  message clause per combination, a region with a join-free plan ignored), and the
  handler end to end on a two-region table (overlapping disjoint ids unmatched; reused
  ids annotate cleanly).

## Answer

The element's region narrows the annotation relation, and the restriction lives on the
AnnData engine beside the sample restriction, never on the Join or the plan.

- `on_region(expr, region=None)` is the sibling of `on_sampleid` on the engine protocol:
  the AnnData engine constrains the plan by a `Where` on the table's declared
  `region_key` equal to `region`, read live from the table's attrs; the spatial frame
  engine passes through. It stands down, returning the plan unchanged, when the table
  carries no region key, when `region` is not among the table's declared regions (every
  INSTANCE and EXPLICIT match), or when the plan already filters the region column, a
  different region included. Membership decides, never the match class.
- `QueryCoordinator.execute(plan, sampleid=None, region=None)`; the annotation-side
  sequence is sample, then region, then select, before the null drop and the grain
  check; the handler always passes `region=element.element_id` for shapes and points; a
  region passed with a join-free plan is ignored.
- The grain messages' restriction clause names exactly what the engine applied: sample,
  region, both, or "no restriction", each detected as its hook returning a changed
  sub-plan; a user-constrained column counts as none.
- Recorded: spec §AnnData engine, §Coordinator (per-engine flow, annotation-side
  sequence), §Grain rule, §Handler conversion step 5, Testing Decisions seams 2, 4 and 6;
  ADR 0010 amended in place; glossary entries Annotation relation and Grain rule.
- Build: ticket 21, testing the AnnData engine, the coordinator and the handler end to
  end (a two-region table: overlapping disjoint ids unmatched, reused ids annotate
  cleanly), each for its own delta.
- Rejected: a resolver-side `Where` conjunct (puts region metadata on the plan that ADR
  0007 keeps to `table_name`, and misses prebuilt plans); documenting a
  region-unique-ids requirement (leaves the silent case silent and the false grain
  violation standing); one generalized `restrict(sampleid, region)` hook (a loose label
  and an element identity are different kinds of scope, and the rename touches every
  engine's docs and tests).
