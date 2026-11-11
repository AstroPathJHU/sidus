# A multi-column projection refuses a non-flat read at compile

Type: build
Status: done
Blocked by: None
Skills: sidus-dataflow-management, sidus-pytest-conventions, sidus-exceptions

## What to build

On the AnnData backend, a projection of several columns holds flat reads, one value per
row, and scalars only. A spanning, wide, or ragged read beside another column is refused
at compile, before any read, with a message written from what the select lowering
knows: it leads with the fact and names the read, its shape, and the column it sits
beside, then gives the general remedy. The message is: "Cannot read %r, a %s read,
beside %r in one relation: every column of a frame holds one value per row. Project it
alone, or reduce it to one value per row first." It replaces the raw pandas error about
one-dimensional per-column arrays and the awkward error about irregular subarrays the
same projection raises today.

The rule lives in the select lowering, where the projection is built, and not in the
clause compile the mask, subset-table, and restriction forms share: a subset table
legitimately holds a layer beside metadata columns.

## Acceptance criteria

- [x] A spanning read, a wide read, and a ragged read each beside a flat column are
      refused at compile with the read and its neighbor named
- [x] A scalar reduction beside a flat column projects as it does today
- [x] A block projected alone returns as the store holds it, as it does today
- [x] A subset table holding a layer beside a metadata column is unchanged
- [x] The message constant follows the query exceptions' log-then-raise pattern
- [x] The pins land in the AnnData select evaluation test class beside its refusal
      parametrizations
