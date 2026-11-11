# The block is one record and an alias reads its store as stored

Type: build
Status: Done
Blocked by: 04
Skills: sidus-dataflow-management, sidus-pytest-conventions, codebase-design

## What to build

The AnnData grouped plan's compiled participants become key reads, operands, mask, and
one optional block record, replacing the dictionary of block names by position, the
hides flag, and the hiding callable that are set or unset together. The block record
holds the block operand's position among the operands, its column names, and its hiding
rule: nothing when the filter drops rows, the complement of the compiled mask over the
block, transposed for a spanning mask on a var plan, when the filter hides entries of a
dense block, and the value predicate when it hides entries of a sparse block. It is
built at compile time. The reducers mapping, each reduced label's operator and a block's
per column, derives from the participants record. The hidden-entries closure folds into
the block's hiding rule, and the run-time sparse refusal it carried is deleted: every
compiled block read returns dense and only the address read keeps the store sparse, so
the compile-time check over the addressed block is the one place that refusal can fire.

The block address read is chosen by the operand's base column under any alias, not by
the operand's node type. Today an alias on the operand skips the address read, so a
sparse matrix is densified and a filter the bare column refuses passes. After the change
the aliased operand reads the store as stored and meets the same refusal.

Every refusal stays where it is raised today; moving them is the next ticket.

## Acceptance criteria

- [x] The participants record carries key reads, operands, mask, and one optional block
      record; no flag or callable is set beside it
- [x] The run-time sparse refusal is gone and the compile-time refusal fires unchanged
- [x] A bare column under an alias, as the block of a grouped plan, reads a sparse store
      sparse and is refused by a filter on another store exactly as the bare column is
- [x] The sparse block filter test gains the aliased operand as a second case
- [x] The three grouped test classes on the AnnData engine stay green unchanged
