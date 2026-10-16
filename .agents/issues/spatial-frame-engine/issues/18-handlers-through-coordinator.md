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

**Status:** done

- [x] `get_annotated_table(element_id, bbox=None, scope=None)` keeps its signature and
      runs: fetch frame and element; bbox filtering first; table-name consistency
      validation kept in the handler; engines built per call with no cache (the spatial
      frame engine over the clipped frame, the AnnData engine over the named table or
      `None`); the coordinator's `execute` with `sampleid=element.sampleid` always passed;
      the existing `_reset_index` tail.
- [x] The handler's frame-column `where` helper, the table-annotation method, and the
      tables-handler import are removed; `get_shape(s)`, `get_points_table(s)`, bbox
      filtering, default bounds, and `_reset_index` are unchanged.
- [x] `mask=` is removed from the engine protocol's and the AnnData engine's `select_data`,
      from `Query.data_from_query`, and from `TablesHandler.get_data`, with their
      parameter docs and the tests that exercised it; filtering has one spelling, a `where`.
- [x] `PointsHandler` is exported from the handlers package beside `ShapesHandler`; the
      renderer imports it from the public path.
- [x] Output contract tests at the handler seam: a matched NaN-labeled row is kept; int
      and categorical labels keep their dtypes under `inner`; one key column when names
      match and both when they differ; pandas row order preserved; frame-side duplicate
      keys annotate many-to-one; a null frame key drops under `inner` and keeps null
      labels under `left`; `left` keeps every spatial row.
- [x] End to end: the index-key-only fixture scenario resolves and annotates through
      `ShapesHandler.get_shape`, proving the live declared-keys read; `PointsHandler.get_points_table`
      on the multi-partition points factory with a resolved table returns a lazy dask frame
      under a raising scheduler; the table-less dask path stays lazy.
- [x] Existing handler and plotting tests that pinned the dropped quirks (float-coerced
      labels, dropped NaN rows) are updated to the new contract, with no assertion
      weakened beyond that delta.
- [x] AGENTS.md: the Query bullet names the coordinator module, the Access bullet says
      handlers execute plans through the coordinator, and `PointsHandler` is listed on the
      public handlers path.
- [x] Every row of the spec's "Behavior changes against the baseline" table holds end to
      end; docstrings on the handler methods describe the annotated frame contract; ruff
      check and format pass; targeted pytest nodes pass with warnings as errors.

## Comments

### Landing note (ticket 18)

Behaviours landed and their owning test nodes (`tests/tools/handlers/test__annotated.py`
unless noted):

- Handler is a thin wrapper over the coordinator (`get_annotated_table`; `_reset_index`
  tail kept; where helper, table-annotation method and tables-handler import removed):
  every node in `TestShapesAnnotatedFrame` and `TestPointsAnnotatedFrame`; the
  pre-existing `TestShapesHandler` / `TestPointsHandler` nodes pass unchanged.
- NaN-labeled matched row kept: `test_a_matched_row_is_kept_when_its_label_is_missing`.
- Dtypes kept under `inner`: `test_labels_keep_their_dtypes_when_the_join_is_inner`.
- One key column / both: `test_one_key_column_is_returned_when_the_binding_names_match`,
  `test_both_key_columns_are_returned_when_the_binding_names_differ`.
- Pandas row order: `test_frame_row_order_is_kept_when_the_table_is_ordered_differently`.
- Frame-side duplicate keys annotate many-to-one:
  `TestPointsAnnotatedFrame.test_the_frame_stays_lazy_when_points_resolve_a_table_or_none`
  (several points per instance id), now folded into one lazy test with the table-less path.
- Integer label becomes float under `left` with an unmatched row:
  `test_an_integer_label_becomes_float_when_a_row_is_unmatched_under_left`.
- Null annotation key dropped before the merge:
  `test_a_null_annotation_key_matches_nothing_when_the_frame_key_is_null`.
- Key dtypes promoted or refused: `test_the_keys_are_promoted_when_their_integer_widths_differ`,
  `test_the_keys_are_refused_when_their_kinds_differ` (`MergeKeyTypeError` through the handler).
- The joined frame keeps its transformations:
  `test_the_transform_is_kept_when_the_frame_is_annotated`.
- Null frame key drops under `inner`, keeps null labels under `left`:
  `test_a_null_frame_key_follows_the_policy_when_the_frame_key_has_a_gap`.
- `left` keeps every spatial row:
  `test_unannotated_rows_follow_the_policy_when_the_table_lacks_an_instance`.
- Shared-key scenario end to end:
  `test_labels_come_from_the_shared_key_table_when_only_the_index_key_matches`.
- Lazy dask, with and without a table:
  `TestPointsAnnotatedFrame::test_the_frame_stays_lazy_when_points_resolve_a_table_or_none`.
- Grain rule and full operator set reach the handler:
  `test_the_grain_rule_raises_when_the_table_repeats_an_instance`,
  `test_the_rows_above_the_threshold_are_returned_when_where_is_a_comparison`.
- `mask=` removed from the protocol, `AnnDataEngine`, `SpatialFrameEngine`,
  `Query.data_from_query`, `TablesHandler.get_data`; the tests that exercised it are
  deleted (`test__query.py`, `backends/test__anndata.py`) or edited to drop the `mask=`
  half (`backends/test__spatial_frame.py`). `PointsHandler` is exported and the renderer
  imports both handlers from `sidus.tools.handlers`.

Readings where the ticket and spec were silent:

- `SpatialFrameEngine.select_data` also carried `mask=`; the ticket lists only the
  protocol and the AnnData engine, but the protocol-parity test (`test__base.py`)
  requires the signatures to match, so it is removed there too.
- The default-bounds computation for a points element (`bbox_from_points_model`) computes
  the dask frame. It is existing, unchanged behaviour outside this ticket, so the lazy
  tests give the handler an explicit `bbox`, which skips it. A points handler without a
  bbox still computes once for its bounds.
- The table is looked up as `sdata.tables[table_name]` from the validated table name;
  engines are built per call.
- `test__coordinator.py`'s `_DaskTableEngine` double dropped its `mask` parameter, now
  absent from the engine it subclasses.
- No plotting test pinned a dropped quirk; none changed.

Code review changes (2026-10-16): the engine's per-chunk merge carries the frame's `attrs`
(the `transform`) onto the merged GeoDataFrame, so `ShapesHandler.get_shape` hands the
renderer a transformable frame (`TestMergeSemantics::test_the_frame_attrs_survive_when_a_geodataframe_is_merged`,
`TestShapesAnnotatedFrame::test_the_transform_is_kept_when_the_frame_is_annotated`,
`tests/plotting/test_spatial_plots.py::TestSpatialPlotShowWithPointsShapes::test_draws_the_shapes_when_they_are_colored_by_a_table_label`),
and promotes every named index level to a column, MultiIndex levels included
(`test_a_named_index_comes_back_as_a_column_when_it_is_not_the_binding_key`,
`test_both_levels_come_back_as_columns_when_a_compound_key_names_a_multi_index`). Handler-seam
pins added for the three untested baseline rows (float under `left`, null annotation key,
key dtype promoted or refused). The `where`-comparison test names its rows exactly, the
points count is a literal, and the two laziness tests are one. Open: a compound binding on two
index levels is still unreachable through the coordinator, because the frame engine's
`compile_column` reads only a single `index.name`; the coordinator's frame-key check reading
`index.names` waits on that change.
