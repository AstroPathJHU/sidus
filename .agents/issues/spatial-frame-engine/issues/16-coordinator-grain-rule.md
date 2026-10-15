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

**Status:** ready-for-agent

- [ ] Prefactor, landed green before any grain work: the GeoDataFrame, multi-partition
      dask, and either-frame fixtures move to one query-level test conftest visible to
      both the coordinator and the backend test modules, built from the spatial frame
      engine's literal column set (score, phenotype, immune, count) and kept
      function-scoped because tests mutate them in place; the cell ids and literal
      columns move to the shared static test data; the raising dask scheduler moves to
      the shared test helpers, since ticket 18's handler tests need it from another
      subpackage. The coordinator's table fixture and its join, label, and renaming-engine
      helpers stay local. Both modules' test counts are unchanged and pass.
- [ ] The annotation-side sequence is complete and ordered: normalize, materialize a dask
      relation once, validate `right_on` present, drop rows with a null in any binding
      component, deduplicate a where-only relation or check a labeled relation for
      uniqueness on `right_on`, then `merge` with a pandas `other`; no `isin` pushdown
      exists on either frame type.
- [ ] Uniqueness is checked on the `right_on` column(s) after sample restriction and the
      user's `Where`, as a tuple for compound bindings, for `inner` and `left` alike; a
      `Where` that leaves one row per key passes; frame-side keys are never read.
- [ ] Two messages in the coordination family, selected by whether the binding equals the
      declared grain (or the compound equals the region-key/instance-key pair):
      `GRAIN_FINER_THAN_BINDING` and `GRAIN_VIOLATED`; each names the table, the declared
      grain and region key, the binding, the sample restriction applied or "none", the
      repeated-key count, one example key, and the three remedies (bind on the grain key,
      restrict with a one-row-per-instance `where`, aggregate before loading).
- [ ] Grain-assertion verification on entry, with the table's declared keys re-read:
      every table-side `Column.instance_key` in the projection, the filter, and the join's
      right Column is checked, a `str` against the declared `instance_key` and a tuple
      against the region-key/instance-key pair; a mismatch raises the
      `INSTANCE_KEY_MISMATCH` case naming the declared and asserted keys.
- [ ] Frame-side null keys are untouched: they drop under `inner` and keep null labels
      under `left`.
- [ ] Tests at the coordinator seam: a duplicate binding on a labeled sub-plan raises for
      `inner` and `left`; a compound binding checks the tuple and distinct tuples with
      repeated components pass; a one-row-per-key `Where` passes;
      `GRAIN_FINER_THAN_BINDING` names table, grain, binding, count, example key, and the
      three remedies, and `GRAIN_VIOLATED` names the sample restriction or "none"; null
      annotation keys drop before the check and the merge while frame-side nulls behave
      as above; a where-only side on a finer-grained table deduplicates under both
      policies without raising; a dask frame plus a duplicate relation raises before any
      compute under a raising scheduler; a dask annotation relation is computed exactly
      once and the frame never; the assertion check passes and fails for `str` and tuple.
- [ ] Docstrings for the grain rule on the coordinator; ruff check and format pass;
      targeted pytest nodes pass with warnings as errors.
