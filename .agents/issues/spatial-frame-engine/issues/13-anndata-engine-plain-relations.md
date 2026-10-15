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

**Status:** ready-for-agent

- [ ] The select evaluator's index helper and the labeling branch of single-column
      projection are deleted; `select_data` returns one projection as the bare read and
      several as an unlabeled frame, exactly as its docstring states.
- [ ] `CompiledExpr.instance_key` is kept as output-grain tracking: copied from the Column
      when a column compiles, cleared by a flat or 2-D `Agg`, kept by a ragged one, never
      filled from the table's declared keys; its docstring says it is read by nothing.
- [ ] A field equal to a named obs (or var) index name reads that index as a Series named
      by it; an unnamed index is not addressable; when a name is both a column and the
      index name the column wins.
- [ ] The seam module's module and protocol docstrings say engines return relations and
      the coordinator aligns them by projected keys; the "labeled by the plan's
      `instance_key`" hook is gone from every docstring.
- [ ] The instance-key index tests become tests of tracking on the compiled artifact, not
      of output shape; new tests cover index-by-name and column-wins at the engine seam.
- [ ] `select_data`'s one-projection contract is unchanged for the tables handler's
      analysis callers; their targeted tests pass.
- [ ] `mask=` is untouched in this ticket; ruff check and format pass; targeted pytest
      nodes pass with warnings as errors.
