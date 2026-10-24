# A wide mask selects within the store it was read from

Type: build
Status: ready-for-agent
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

- [ ] A wide predicate with the same store projected returns that store as a masked array
      with the failing elements masked; pinned on the engine.
- [ ] A wide predicate with nothing projected, a flat projection, or another store
      projected raises the new compile-error case; the message names the projection and
      the store; pinned on the engine and in the exceptions tests per the exceptions
      conventions.
- [ ] In the table form, a wide predicate with the store projected keeps every row and
      masks that store in the copy, the mask surviving `.copy()`; without the store
      projected the table form raises the mask-shape error; pinned on the engine.
- [ ] `select_masks` returns the wide mask for the same plans; pinned on the engine.
- [ ] The mask-shape error's message describes the remaining case accurately.
- [ ] Targeted pytest on the engine and exceptions tests passes; ruff check and format
      pass on every touched file.
