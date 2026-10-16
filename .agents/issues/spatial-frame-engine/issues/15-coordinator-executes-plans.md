# 15: Coordinator executes joined and join-free plans

**What to build:** A developer hands `QueryCoordinator` two engines and a resolved plan
built as prebuilt IR, with no resolver involved, and gets back the annotated frame:
a join-free plan runs on the spatial frame engine alone, a joined plan is split by side,
the binding key is projected into the annotation sub-plan, and the two relations merge
column to column through the capability protocol. Every contract violation raises
through one coordination family. The grain rule is ticket 16, so a duplicate binding
can still multiply rows after this ticket. Spec: Implementation Decisions → Coordinator;
Testing Decisions seam 4 (non-grain obligations); ADRs 0007 and 0009.

**Blocked by:** 12 (five-field `Join` node), 13 (AnnData engine returns plain
relations), 14 (spatial frame engine with lazy merge).

**Skills:** codebase-design, sidus-dataflow-management, sidus-exceptions,
sidus-pytest-conventions

**Status:** done

- [x] `QueryCoordinator(frame_engine, table_engine=None)` lives in its own module and is
      exported from the query package; one public method `execute(plan, sampleid=None)`
      returns the merged spatial frame, lazy for dask.
- [x] Uniform entry: a join-free plan executes on the spatial frame engine alone; a joined
      plan splits and merges; a plan carrying a Join with `table_engine=None` raises.
- [x] Side contract validated at entry: `left` is not table-addressed, `right` is
      table-pinned and `is_resolved`; a partial Join is refused, never completed; no
      metadata-based swapping.
- [x] `Where` splitting partitions top-level AND conjuncts by side and refuses any
      cross-relation predicate (an OR/XOR spanning sides, or a frame column compared
      against a table-side expression).
- [x] Whole-frame semantics: the output carries the whole filtered frame plus the
      projected labels; a frame-side projection is validated to exist and never narrows.
- [x] Binding-key projection: every annotation sub-plan projects `right_on` first (one
      Column per compound name) then the labels, skipped when `right_on` is already an
      output label and not skipped for an alias of it; a where-only side projects the key
      alone, and `how` applies uniformly there.
- [x] Per-engine flow is `on_sampleid` then `select_data`; a 1-D annotation result is
      normalized to a one-column relation; `right_on` is validated as column(s) of that
      relation and `left_on` as a column or index level of the frame from metadata only;
      the filtered frame sub-plan result is passed to `merge` as `data`; a frame engine
      without `SupportsMerge` raises.
- [x] `QueryCoordinationError`, a `SidusValueError` in the query exception module and
      exported, with message constants on the coordinator for `UNRESOLVED_JOIN`,
      `SIDE_CONTRACT`, `CROSS_RELATION_PREDICATE`, `MERGE_UNSUPPORTED`,
      `TABLE_ENGINE_MISSING`, and `KEY_MISSING`; each raised case is tested by a
      distinctive part of its message.
- [x] Tests in a new coordinator test module with real engines over small frames and
      tables: join-free and joined entry on pandas and dask frames, the projection rewrite
      and its alias case, each error above, `inner` and `left` on labeled and where-only
      sides, and no compute on a dask frame under a raising scheduler.
- [x] Public docstrings; ruff check and format pass; targeted pytest nodes pass with
      warnings as errors.

## Comments

Implemented in `src/sidus/tools/query/_coordinator.py`, tested in
`tests/tools/query/test__coordinator.py`. Readings recorded at implementation:

- `UNRESOLVED_JOIN` covers a Join with any of the four slots missing; `SIDE_CONTRACT`
  covers a complete Join whose `left` is table-addressed or whose `right` is not
  table-pinned, so a swapped Join reports the side contract rather than "unresolved".
  The checks run in that order, then `TABLE_ENGINE_MISSING`, then `MERGE_UNSUPPORTED`,
  all before either engine runs. `SupportsMerge` became `runtime_checkable` so the
  capability is an `isinstance` check.
- A projection reading both relations is refused through `CROSS_RELATION_PREDICATE`,
  like a conjunct; `join.left` is validated with the frame-side projections (compiled,
  never narrowing). `join.right` is not evaluated beyond the side contract; the binding
  key is always projected as `Column(field=right_on, table_name=T)`.
- A projection's output label is its alias label or its column's name; an `Agg` has
  none, so it never stands in for the key.
- `KEY_MISSING` on the annotation side cannot fire with the AnnData engine, whose output
  names match the coordinator's labels; its test hands a table engine that renames its
  relation's columns.
- The annotation relation is passed to `merge` as returned (pandas from the AnnData
  engine); the dask materialize-once, null-key drop, where-only dedup, and grain checks
  are ticket 16, so the where-only tests here use a table unique on its key.

Code review (standards, spec, science) changes: a plan without a Join reaches the frame
engine whole, so a table-addressed column raises `CompileError` instead of being dropped
(`TestJoinFreeEntry::test_the_plan_is_refused_when_it_addresses_a_table_without_a_join`);
a table-side column naming another table raises `SIDE_CONTRACT`
(`TestCoordinationErrors::test_the_plan_is_refused_when_a_table_side_column_names_another_table`);
a `left` reading any table column reports `SIDE_CONTRACT`; the 1-D relation is named by
`right_on`; the docstring states that table labels win a name collision and that a
table-side filter under `left` leaves excluded rows with missing labels. Decided with Ben:
a projection aliased to `right_on` is the key by declaration (literal skip rule, recorded
in the spec). Not taken: moving the message formats onto `QueryCoordinationError` (the
spec puts them on the coordinator); bundling the split sub-plan into a type (private,
three call sites).

2026-10-16, decided with Ben: the annotation-side `KEY_MISSING` check is removed as dead
code. Every `right_on` name is either projected into the annotation sub-plan by the
coordinator or already an output label, and engines name relation columns by label, so the
check could only fire for an engine breaking that contract; its renaming-engine test went
with it. `KEY_MISSING` now names the frame alone (`FRAME_KEY` and `TABLE_KEY` removed) and
is pinned by
`TestCoordinationErrors::test_the_plan_is_refused_before_any_compute_when_the_frame_lacks_the_binding_key`.
