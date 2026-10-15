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

**Status:** ready-for-agent

- [ ] `QueryCoordinator(frame_engine, table_engine=None)` lives in its own module and is
      exported from the query package; one public method `execute(plan, sampleid=None)`
      returns the merged spatial frame, lazy for dask.
- [ ] Uniform entry: a join-free plan executes on the spatial frame engine alone; a joined
      plan splits and merges; a plan carrying a Join with `table_engine=None` raises.
- [ ] Side contract validated at entry: `left` is not table-addressed, `right` is
      table-pinned and `is_resolved`; a partial Join is refused, never completed; no
      metadata-based swapping.
- [ ] `Where` splitting partitions top-level AND conjuncts by side and refuses any
      cross-relation predicate (an OR/XOR spanning sides, or a frame column compared
      against a table-side expression).
- [ ] Whole-frame semantics: the output carries the whole filtered frame plus the
      projected labels; a frame-side projection is validated to exist and never narrows.
- [ ] Binding-key projection: every annotation sub-plan projects `right_on` first (one
      Column per compound name) then the labels, skipped when `right_on` is already an
      output label and not skipped for an alias of it; a where-only side projects the key
      alone, and `how` applies uniformly there.
- [ ] Per-engine flow is `on_sampleid` then `select_data`; a 1-D annotation result is
      normalized to a one-column relation; `right_on` is validated as column(s) of that
      relation and `left_on` as a column or index level of the frame from metadata only;
      the filtered frame sub-plan result is passed to `merge` as `data`; a frame engine
      without `SupportsMerge` raises.
- [ ] `QueryCoordinationError`, a `SidusValueError` in the query exception module and
      exported, with message constants on the coordinator for `UNRESOLVED_JOIN`,
      `SIDE_CONTRACT`, `CROSS_RELATION_PREDICATE`, `MERGE_UNSUPPORTED`,
      `TABLE_ENGINE_MISSING`, and `KEY_MISSING`; each raised case is tested by a
      distinctive part of its message.
- [ ] Tests in a new coordinator test module with real engines over small frames and
      tables: join-free and joined entry on pandas and dask frames, the projection rewrite
      and its alias case, each error above, `inner` and `left` on labeled and where-only
      sides, and no compute on a dask frame under a raising scheduler.
- [ ] Public docstrings; ruff check and format pass; targeted pytest nodes pass with
      warnings as errors.
