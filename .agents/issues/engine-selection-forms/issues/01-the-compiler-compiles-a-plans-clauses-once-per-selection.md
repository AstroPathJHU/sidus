# The compiler compiles a plan's clauses once per selection

Type: build
Status: done
Blocked by: None
Skills: sidus-dataflow-management, sidus-pytest-conventions, sidus-documentation, sidus-uv-commands

## What to build

A prefactor with no behavior change on the public surface. The AnnData compiler gains one
operation that compiles a plan's projections and its filter together and validates them
for a stated use: applied to the projection, as the data form needs, or standing alone, as
the mask and table forms need. When the mask stands alone the only check is that the
filter produces a mask; the ragged-filter and spanning-filter refusals belong to the
applied use. The compiler's select lowering, the engine's mask selection, and the engine's
table selection all call this operation, so a plan's clauses are compiled in exactly one
place and the three forms cannot drift. An analyst sees no difference yet, except that
`query_mask` now returns a ragged mask or a two-dimensional mask when the attached plan
also projects a flat column, instead of refusing.

## Acceptance criteria

- [x] The compiler exposes the clause-compiling operation taking a plan and the use, and
      returns the compiled projections and the compiled mask (or none); groupby is refused
      there and nowhere else.
- [x] `compile_select`, `select_masks`, and `select_table` obtain their compiled clauses
      from that operation; no other site compiles a plan's projections or filter.
- [x] The mask form validates only that the filter is a mask: `select_masks` on a plan
      projecting a flat column with a ragged filter returns the ragged mask, and with a
      spanning filter returns the two-dimensional mask; pinned on the engine.
- [x] The data form keeps today's refusals for a ragged filter on a flat projection and a
      spanning filter on an axis-aligned projection; the existing engine pins pass.
- [x] Every existing engine, query wrapper, tables handler, and coordinator test passes
      unchanged apart from the mask-form pins above.
- [x] Targeted pytest on the engine and tables handler tests passes; ruff check and format
      pass on every touched file.

## Comments

- 2026-10-23: Landed. The AnnData compiler exposes `compile_clauses(plan, applying=...)`,
  which refuses groupby, compiles the projections and the filter, and validates the filter
  for its use; `compile_select` (applied), `select_masks`, and `select_table` (standing
  alone) read their clauses from it. The mask form returns a ragged or two-dimensional mask
  beside a flat projection, pinned at
  `tests/tools/_query/backends/test__anndata.py::TestSelectEvaluation::test_the_mask_form_keeps_the_filters_shape_when_a_flat_column_is_projected`.
  The table form's narrowing still compiles each projection's leaf columns to learn where
  they resolve; ticket 03 replaces that walk with the compiled projections.
