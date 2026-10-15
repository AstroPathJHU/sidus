# 18: Handlers annotate through the coordinator

**What to build:** The user stories land. `get_shape` and `get_points_table` return an
annotated frame produced by the coordinator: a true inner join by default with
preserved dtypes and NaN-labeled rows kept, `left` as an opt-in policy, both key
columns when the names differ, frame-side duplicates allowed, the shared-key scenario
working end to end, and a lazy dask path with no compute in the handler. The old
assign-then-drop routine, the handler's own frame filter, and the `mask=` parameter at
all three depths are gone; `PointsHandler` is public. Spec: Implementation Decisions →
Handler conversion and Behavior changes against the baseline; Testing Decisions seam 6.

**Blocked by:** 16 (grain rule and grain-assertion verification), 17 (resolver
synthesizes the binding).

**Skills:** sidus-dataflow-management, sidus-pytest-conventions, sidus-documentation,
writing-for-agents (for the AGENTS.md lines), fixture-backed-probe-runs (for any
laziness probe)

**Status:** ready-for-agent

- [ ] `get_annotated_table(element_id, bbox=None, scope=None)` keeps its signature and
      runs: fetch frame and element; bbox filtering first; table-name consistency
      validation kept in the handler; engines built per call with no cache (the spatial
      frame engine over the clipped frame, the AnnData engine over the named table or
      `None`); the coordinator's `execute` with `sampleid=element.sampleid` always passed;
      the existing `_reset_index` tail.
- [ ] The handler's frame-column `where` helper, the table-annotation method, and the
      tables-handler import are removed; `get_shape(s)`, `get_points_table(s)`, bbox
      filtering, default bounds, and `_reset_index` are unchanged.
- [ ] `mask=` is removed from the engine protocol's and the AnnData engine's `select_data`,
      from `Query.data_from_query`, and from `TablesHandler.get_data`, with their
      parameter docs and the tests that exercised it; filtering has one spelling, a `where`.
- [ ] `PointsHandler` is exported from the handlers package beside `ShapesHandler`; the
      renderer imports it from the public path.
- [ ] Output contract tests at the handler seam: a matched NaN-labeled row is kept; int
      and categorical labels keep their dtypes under `inner`; one key column when names
      match and both when they differ; pandas row order preserved; frame-side duplicate
      keys annotate many-to-one; a null frame key drops under `inner` and keeps null
      labels under `left`; `left` keeps every spatial row.
- [ ] End to end: the index-key-only fixture scenario resolves and annotates through
      `ShapesHandler.get_shape`, proving the live declared-keys read; `PointsHandler.get_points_table`
      on the multi-partition points factory with a resolved table returns a lazy dask frame
      under a raising scheduler; the table-less dask path stays lazy.
- [ ] Existing handler and plotting tests that pinned the dropped quirks (float-coerced
      labels, dropped NaN rows) are updated to the new contract, with no assertion
      weakened beyond that delta.
- [ ] AGENTS.md: the Query bullet names the coordinator module, the Access bullet says
      handlers execute plans through the coordinator, and `PointsHandler` is listed on the
      public handlers path.
- [ ] Every row of the spec's "Behavior changes against the baseline" table holds end to
      end; docstrings on the handler methods describe the annotated frame contract; ruff
      check and format pass; targeted pytest nodes pass with warnings as errors.
