# Derive the test dataset into the repo

Type: task
Status: resolved
Blocked by: 10

## Question

Produce the derived dataset ticket 10 decided on, so ticket 13 can see its shape.

From `~/code/data/Xenium_Prime_Mouse_Ileum_tiny_outs` (and any second bundle ticket 10
named), write the trimmed tree under `tests/data` with the attribution file, run the
upstream reader over it to confirm every retained element still loads without a
warning, and record: the file list and total size, the cell, nucleus, and transcript
counts, the image shape and pyramid levels, and the command or script that produced
it so the derivation is reproducible. If ticket 10 chose a synthetic writer instead of
or beside the real tree, this ticket produces only the real tree; the writer is build
work for `to-tickets`.

## Comments

### 2026-11-05 closed as out of scope

Ruled out of scope by [Supported XOA versions and input formats](01-supported-xoa-versions-and-input-formats.md):
Ben decided no test data is committed or stored on disk by this effort. Loader tests
build their XOA output on the fly through a `sidus.testing.test_io` writer, so there is
no derived tree to produce. The writer is build work for `to-tickets`. Not a step on
the route; recorded in the map's Out of scope section, not in Decisions so far.
