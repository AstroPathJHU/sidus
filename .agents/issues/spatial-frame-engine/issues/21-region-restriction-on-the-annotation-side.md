# 21: Region restriction on the annotation side

Type: build
Status: done
Blocked by: None
Skills: sidus-dataflow-management, sidus-exceptions, sidus-pytest-conventions, sidus-documentation

## What to build

A table that annotates several regions of one sample contributes only the element's rows
when a shapes or points element is annotated. The AnnData engine gains `on_region`, the
sibling of `on_sampleid`; the coordinator applies it after the sample restriction and
before the null drop and the grain check; the handler passes the element id; and the
grain messages name the restrictions applied. A table that does not declare the element
as a region, or a plan that already filters the region column, is left alone. Spec:
Implementation Decisions → AnnData engine (`on_region`), Coordinator (per-engine flow,
annotation-side sequence), Grain rule, Handler conversion step 5; Testing Decisions seams
2, 4 and 6; ADR 0010 as amended; decision ticket 20.

## Acceptance criteria

- [x] `on_region(expr, region=None) -> Select` on the engine protocol. The AnnData engine
      constrains the plan by a `Where` on the table's declared `region_key` equal to
      `region`, read live from the table's attrs, and returns the plan unchanged when the
      table carries no region key, when `region` is not among its declared regions, or
      when the plan already filters the region column. The spatial frame engine passes
      through.
- [x] `QueryCoordinator.execute(plan, sampleid=None, region=None)`; the annotation-side
      sequence is `on_sampleid` → `on_region` → `select_data` → normalize → materialize →
      drop null keys → deduplicate or grain check → `merge`; the frame side calls both
      pass-throughs; a region passed with a join-free plan is ignored.
- [x] The grain messages' restriction clause names exactly what the engine applied:
      sample, region, both, or "with no restriction", each detected as its hook returning
      a changed sub-plan; a user-constrained column counts as none. `GRAIN_VIOLATED` and
      `GRAIN_FINER_THAN_BINDING` keep one argument order and the `GRAIN_REMEDIES` suffix.
- [x] `get_annotated_table` passes `region=element.element_id` beside
      `sampleid=element.sampleid`, for shapes and points alike.
- [x] Tests at the AnnData engine seam: `on_region` applies, and stands down for each of
      the three cases. At the coordinator seam: the restriction precedes the grain check
      (ids reused across two regions pass where they raised); the message clause for each
      combination of sample and region applied; a region with a join-free plan is
      ignored. At the handler seam, end to end on a two-region table built by the
      factories: disjoint ids overlapping the element's own leave the other region's cells
      unmatched (dropped under `inner`, null-labeled under `left`), and ids reused across
      regions annotate cleanly. Each seam for its own delta; the glossary's Annotation
      relation and Grain rule entries are already updated.
- [x] Docstrings on the protocol hook, both engines, the coordinator class (its grain
      paragraph) and the handler; ruff check and format pass; targeted pytest nodes pass
      with warnings as errors.

## Comments

### Landing note (ticket 21)

Code: `on_region` on the engine protocol (`backends/_base.py`), `AnnDataEngine.on_region`
(a `Where` on the declared `region_key`, read from `uns["spatialdata_attrs"]` per call),
the `SpatialFrameEngine.on_region` pass-through, `QueryCoordinator.execute(plan,
sampleid=None, region=None)`, and `AnnotatedHandler.get_annotated_table` passing
`region=element.element_id`.

- AnnData engine seam, `tests/tools/query/backends/test__anndata.py::TestRegionRestriction`:
  the restriction is anded onto the plan's own filter; it stands down for no region key,
  an undeclared region, and a plan already filtering the region column. `on_region` joins
  the join-refusal matrix there and in `test__spatial_frame.py`, which also pins the
  pass-through; `test__base.py` pins the protocol signature.
- Coordinator seam, `tests/tools/query/test__coordinator.py`:
  `TestGrainRule::test_ids_reused_across_regions_pass_when_the_relation_is_restricted_to_one`
  (raises without `region`, annotates with it);
  `TestGrainRule::test_the_message_names_the_restrictions_applied_when_the_declared_grain_repeats`
  (none, sample, region, both, neither carried, both user-constrained);
  `TestJoinFreeEntry::test_the_region_is_ignored_when_the_plan_has_no_join`.
- Handler seam, `tests/tools/handlers/test__annotated.py::TestShapesAnnotatedFrame`:
  `test_cells_stay_unmatched_when_only_another_region_annotates_their_ids` (`inner` drops,
  `left` null-labels) and
  `test_labels_come_from_the_element_region_when_ids_are_reused_across_regions`; all three
  cases fail without the handler's `region=` argument.

Readings where the ticket and spec were silent:

- "Already filters the region column" is read against the plan's `where` only. A
  projection of the region column (a label) does not stand the restriction down, unlike
  `on_sampleid`, which walks the whole `Select`.
- A table with no `spatialdata_attrs` at all counts as carrying no region key.
- The no-restriction clause reads "with no restriction" in both grain messages; the
  existing "with no sample restriction" pins were updated.
