# A wide mask selects within the store it was read from

Type: build
Status: done
Blocked by: 02, 03
Skills: sidus-dataflow-management, sidus-pytest-conventions, sidus-exceptions, sidus-documentation, sidus-uv-commands

## What to build

An analyst running `select(column="X_pca", where=where("X_pca", 0, ">"))` gets the
embedding back with the failing elements masked. A column resolved to a dense `obsm` or
`varm` store without a ragged key is a wide read, known at compile from where it
resolves, and a mask built from one is a wide mask holding one boolean per element of
that store. On the data form a wide mask applies to a wide projection of the same store
as a shape-preserving masked array, extending ADR 0002's masked-array rule from the matrix
to the store the mask was read from; applied to anything else, a flat column, the matrix,
the default matrix when nothing is projected, or a wide projection of another store, it
is refused at compile with a new compile-error case naming the projection and the store,
in the style of the ragged-filter and spanning-filter cases. In the table form, when the
plan projects a wide read of that store, every row is kept and that store in the copy
carries the mask as a masked array applied after the copy; without such a projection the
table form raises the mask-shape error, which is now the only place that error is raised.
The mask form returns the wide mask without error.

## Acceptance criteria

- [x] A wide predicate with the same store projected returns that store as a masked array
      with the failing elements masked; pinned on the engine.
- [x] A wide predicate with nothing projected, a flat projection, or another store
      projected raises the new compile-error case; the message names the projection and
      the store; pinned on the engine and in the exceptions tests per the exceptions
      conventions.
- [x] In the table form, a wide predicate with the store projected keeps every row and
      masks that store in the copy, the mask surviving `.copy()`; without the store
      projected the table form raises the mask-shape error; pinned on the engine.
- [x] `select_masks` returns the wide mask for the same plans; pinned on the engine.
- [x] The mask-shape error's message describes the remaining case accurately.
- [x] Targeted pytest on the engine and exceptions tests passes; ruff check and format
      pass on every touched file.

## Comments

- 2026-10-23: Landed. A column resolved to a dense `obsm` or `varm` store without a ragged
  key compiles as a wide read, and a mask built from one is a wide mask naming that store
  (a logical names its first ragged, then first wide, operand's store). The data form
  masks a wide projection of the same store as a shape-preserving masked array and
  refuses every other target, nothing projected, a flat column, or another store, at
  compile with the new `CompileError.WIDE_FILTER` case naming the projection and the
  store. The table form keeps every row and masks that store in the copy, applied after
  the copy, when a projection reads it; otherwise it raises `QueryMaskShapeError`, whose
  message now describes this one remaining case. `select_masks` returns the wide mask for
  all of these plans. The projection name in the ragged-, spanning-, and wide-filter
  messages now renders the node kind as its string (`'column'` for the default matrix)
  rather than the enum repr. No separate exceptions test module exists; the error cases
  and messages are pinned at the raising seam per the exceptions conventions. Owning pins
  in `tests/tools/_query/backends/test__anndata.py::TestWideFilter`:
  `test_the_store_is_masked_in_shape_when_the_plan_projects_it`,
  `test_the_data_form_refuses_any_target_but_the_store_and_the_mask_form_returns_it`,
  `test_every_row_is_kept_and_the_store_masked_when_the_table_form_projects_it`, and
  `test_the_table_form_is_refused_when_the_plan_does_not_project_the_store`; the former
  `TestTableSelection::test_the_selection_is_refused_when_an_aligned_mask_holds_several_booleans_per_row`
  is replaced by the last of these.
