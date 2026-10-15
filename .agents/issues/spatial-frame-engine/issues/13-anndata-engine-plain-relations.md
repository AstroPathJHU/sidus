# 13: AnnData engine returns plain relations

**What to build:** The AnnData engine stops labeling output by `Column.instance_key`
and returns what it reads: one projection as the bare read, several as an unlabeled
frame. A named obs or var index becomes addressable as a field, so a shared-key or
explicit `right_on` that names an index level can be projected. The seam documentation
describes engines that return relations aligned by projected keys. Green on its own:
nothing in the package sets `instance_key` today, and `mask=` stays until its only
caller is converted in ticket 18. Spec: Implementation Decisions → AnnData engine;
Testing Decisions seam 2; ADR 0009.

**Blocked by:** None (can start immediately).

**Skills:** sidus-dataflow-management, sidus-pytest-conventions, sidus-documentation

**Status:** done

- [x] The select evaluator's index helper and the labeling branch of single-column
      projection are deleted; `select_data` returns one projection as the bare read and
      several as an unlabeled frame, exactly as its docstring states.
- [x] `CompiledExpr.instance_key` is kept as output-grain tracking: copied from the Column
      when a column compiles, cleared by a flat or 2-D `Agg`, kept by a ragged one, never
      filled from the table's declared keys; its docstring says it is read by nothing.
- [x] A field equal to a named obs (or var) index name reads that index as a Series named
      by it; an unnamed index is not addressable; when a name is both a column and the
      index name the column wins.
- [x] The seam module's module and protocol docstrings say engines return relations and
      the coordinator aligns them by projected keys; the "labeled by the plan's
      `instance_key`" hook is gone from every docstring.
- [x] The instance-key index tests become tests of tracking on the compiled artifact, not
      of output shape; new tests cover index-by-name and column-wins at the engine seam.
- [x] `select_data`'s one-projection contract is unchanged for the tables handler's
      analysis callers; their targeted tests pass.
- [x] `mask=` is untouched in this ticket; ruff check and format pass; targeted pytest
      nodes pass with warnings as errors.

## Comments

Implemented 2026-10-14 (commit 2544c13). Behaviours landed and their owning test nodes,
in `tests/tools/query/backends/test__anndata.py` unless named otherwise:

- One projection is the bare read and several an unlabeled frame, whatever `instance_key`
  the columns carry: `TestInstanceKeyTracking::test_the_projection_is_unlabeled_when_a_grain_is_asserted`
  and `TestSelectEvaluation::test_one_frame_is_returned_when_several_columns_are_projected`.
  The select evaluator's `project` lost its `query_axis` parameter with the index helper.
- `CompiledExpr.instance_key` tracking: copied for a scalar or compound assertion, `None`
  when unasserted on a table that declares `cell_id`, cleared by a flat or 2-D reduction,
  kept by a ragged one:
  `TestInstanceKeyTracking::test_the_artifact_tracks_the_asserted_grain_when_compiled` and
  `::test_the_grain_is_kept_when_a_ragged_field_reduces`.
- A named obs or var index reads as a Series named by it and filters like any field; the
  column wins on a shared name:
  `TestColumnSelection::test_the_index_is_read_as_a_named_series_when_the_field_names_it`
  and `::test_the_column_wins_when_the_index_shares_its_name`. The resolution rule itself
  (an index name resolves to its axis, with and without a `table_key`) is pinned at its
  own seam in `tests/utils/test__tables.py::TestGetOneTableValueKey::test_the_axis_resolves_when_the_key_names_its_index`.

Two readings the spec left implicit, now recorded in its AnnData engine section: the index
Series carries a fresh positional index, like every other read; and without a `table_key`
an index name resolves like an index value, so a name shared between one axis's index and
the other axis's column is ambiguous. "An unnamed index is not addressable" holds by
construction: the IR refuses a bare axis `table_key` with no field, so no test pins it.
`mask=` is untouched; the tables handler and metrics analysis tests pass unchanged.
