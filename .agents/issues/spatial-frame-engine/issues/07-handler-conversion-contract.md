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
