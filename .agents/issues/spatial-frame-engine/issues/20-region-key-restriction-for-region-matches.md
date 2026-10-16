# 20: REGION matches restrict the annotation relation to the element's region

Type: task
Status: open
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
