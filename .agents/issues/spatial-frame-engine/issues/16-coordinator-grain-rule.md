# 16: Grain rule and grain-assertion verification

**What to build:** Annotating a spatial relation never multiplies its rows. Before the
coordinator merges, the annotation relation is checked for one row per binding: a
duplicate raises with a message that names the table, its declared grain, the binding,
the sample restriction, the repeat count, an example key, and the honest V1 remedies.
Null binding keys drop first, a where-only side deduplicates with `any` semantics, a
user `instance_key` is verified against the live table, and a dask annotation relation
is computed exactly once. Spec: Implementation Decisions → Coordinator → Grain rule;
Testing Decisions seam 4 (the nine grain obligations); ADR 0010.

Prefactor first: the coordinator and spatial frame engine test modules carry duplicate
frame fixtures, cell ids, and raising scheduler. Share them before the grain tests are
added, so the new tests build on one copy. The coordinator's frame columns are a subset
of the spatial frame engine's, with identical values, and a probe confirmed every
coordinator test passes on the larger set, so neither module needs its own frames.

**Blocked by:** 15 (coordinator executes joined and join-free plans).

**Skills:** sidus-dataflow-management, sidus-exceptions, sidus-pytest-conventions

**Status:** done

- [x] Prefactor, landed green before any grain work: the GeoDataFrame, multi-partition
      dask, and either-frame fixtures move to one query-level test conftest visible to
      both the coordinator and the backend test modules, built from the spatial frame
      engine's literal column set (score, phenotype, immune, count) and kept
      function-scoped because tests mutate them in place; the cell ids and literal
      columns move to the shared static test data; the raising dask scheduler moves to
      the shared test helpers, since ticket 18's handler tests need it from another
      subpackage. The coordinator's table fixture and its join, label, and renaming-engine
      helpers stay local. Both modules' test counts are unchanged and pass.
- [x] The annotation-side sequence is complete and ordered: normalize, materialize a dask
      relation once, validate `right_on` present, drop rows with a null in any binding
      component, deduplicate a where-only relation or check a labeled relation for
      uniqueness on `right_on`, then `merge` with a pandas `other`; no `isin` pushdown
      exists on either frame type.
- [x] Uniqueness is checked on the `right_on` column(s) after sample restriction and the
      user's `Where`, as a tuple for compound bindings, for `inner` and `left` alike; a
      `Where` that leaves one row per key passes; frame-side keys are never read.
- [x] Two messages in the coordination family, selected by whether the binding equals the
      declared grain (or the compound equals the region-key/instance-key pair):
      `GRAIN_FINER_THAN_BINDING` and `GRAIN_VIOLATED`; each names the table, the declared
      grain and region key, the binding, the sample restriction applied or "none", the
      repeated-key count, one example key, and the three remedies (bind on the grain key,
      restrict with a one-row-per-instance `where`, aggregate before loading).
- [x] Grain-assertion verification on entry, with the table's declared keys re-read:
      every table-side `Column.instance_key` in the projection, the filter, and the join's
      right Column is checked, a `str` against the declared `instance_key` and a tuple
      against the region-key/instance-key pair; a mismatch raises the
      `INSTANCE_KEY_MISMATCH` case naming the declared and asserted keys.
- [x] Frame-side null keys are untouched: they drop under `inner` and keep null labels
      under `left`.
- [x] Tests at the coordinator seam: a duplicate binding on a labeled sub-plan raises for
      `inner` and `left`; a compound binding checks the tuple and distinct tuples with
      repeated components pass; a one-row-per-key `Where` passes;
      `GRAIN_FINER_THAN_BINDING` names table, grain, binding, count, example key, and the
      three remedies, and `GRAIN_VIOLATED` names the sample restriction or "none"; null
      annotation keys drop before the check and the merge while frame-side nulls behave
      as above; a where-only side on a finer-grained table deduplicates under both
      policies without raising; a dask frame plus a duplicate relation raises before any
      compute under a raising scheduler; a dask annotation relation is computed exactly
      once and the frame never; the assertion check passes and fails for `str` and tuple.
- [x] Docstrings for the grain rule on the coordinator; ruff check and format pass;
      targeted pytest nodes pass with warnings as errors.

## Comments

Implemented in `src/sidus/tools/query/_coordinator.py` (`_verify_grain_assertions`,
`_check_grain`, and the annotation-side sequence in `_annotation_relation`), messages in
`src/sidus/logging/exceptions/_query.py`, tests in `tests/tools/query/test__coordinator.py`
(`TestGrainAssertion`, `TestGrainRule`). Readings recorded at implementation:

- Prefactor landed first as its own commit: `SpatialFrameTestData` (cell ids, literal
  columns) in `tests/_data.py`, `refuse_compute` in `tests/_helpers_tests.py`, and the
  `gdf`, `ddf`, `frame` fixtures in `tests/tools/query/conftest.py`; both modules kept
  their counts (41 and 132) and passed.
- Sequence: `on_sampleid` → `select_data` → compute a dask relation once → normalize a 1-D
  result → validate `right_on` → `dropna` on the binding → where-only: `drop_duplicates`;
  labeled: `_check_grain` → `merge` with a pandas `other`. Compute precedes normalization
  because a dask Series cannot be wrapped as a pandas column. `merge` already took a
  pandas `other` after ticket 14 and no `isin` pushdown existed after ticket 15, so a
  duplicate on keys absent from the frame raises on both frame types (pinned).
- Declared keys are read lazily through `get_table_keys(table_engine.data)`: only when a
  table-side column asserts an `instance_key`, or a labeled relation repeats a binding.
  An assertion-free plan over a unique relation never reads `spatialdata_attrs`, so the
  class docstring example over a raw AnnData still runs; a table without attrs that
  repeats a binding surfaces spatialdata's `ValueError`, which the resolver's
  `get_table_keys` call on every candidate rules out.
- Message selection is literal: a compound binding equal to `(region_key, instance_key)`
  reports `GRAIN_VIOLATED`; any other compound, including `(cell_id, phenotype)` on a
  `cell_id`-grained table, reports `GRAIN_FINER_THAN_BINDING`. The repeated-key count is
  the number of distinct binding values that repeat and the example is the first of them,
  a tuple of plain Python scalars for a compound binding. The sample restriction named is
  the one the table engine applied, detected as `on_sampleid` returning a changed sub-plan:
  "with restriction to sample 'S'", or "with no sample restriction" when no sample was
  passed, the table does not carry it, or the plan already constrains the sample key.
- The grain and `INSTANCE_KEY_MISMATCH` constants live on `QueryCoordinationError` beside
  ticket 15's cases (the established home), the two grain formats sharing one argument
  order and a `GRAIN_REMEDIES` suffix.
- A dask annotation relation is proven computed once with a `dd.DataFrame.compute` spy
  and a table engine double returning a two-partition dask frame; the AnnData engine
  returns pandas, so V1 introduces no compute.

Code review (standards, spec, science) changes: the restriction named in a grain message is
the one the engine applied rather than the `sampleid` passed, with a not-carried sample
pinned; a compound binding equal to `(region_key, instance_key)` is pinned as
`GRAIN_VIOLATED`; the example key comes from `itertuples`, so a mixed-dtype compound reports
plain scalars (`('test_cell_1', 1)`, not `np.int64(1)`), pinned with a `cell_id`/`count`
binding; the `INSTANCE_KEY_MISMATCH` test matches the asserted key, the table, and both
declared keys; message tests use `match=` with `re.escape` over substring blocks; expected
ids are literals; a `_compound_join` helper replaces the repeated compound join. Not taken:
a `_run` helper over the inline `QueryCoordinator(...)` construction, which ticket 15's tests
use throughout; a nullable `Int64` null-drop case, probed correct by the science review.
