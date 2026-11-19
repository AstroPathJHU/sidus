# One predicate accepts a grouped shape and the sparse block reduces per family

Type: build
Status: Done
Blocked by: 08
Skills: sidus-dataflow-management, sidus-exceptions, sidus-pytest-conventions

## What to build

The AnnData engine judges a grouped plan's shapes by acceptance, not by enumerating
refusals. A block operand is accepted when it is the plan's only block, under flat keys,
unaliased, on the plan's axis, with its column names distinct from every key and reduced
label; one predicate decides that and one message states the accepted shape and names
the operand, replacing the five block messages (block under a ragged key, block alias,
mixed axis, one block, duplicate block label) and the three checks that raise them. A
grouping key is accepted when it is a flat, non-floating column on the plan's axis; one
predicate and one message replace the opposite-axis, block-key, and float-key refusals.
The value rules stay as they are, since they judge values and not shapes: a listed group
outside a categorical key's categories, the filter's reach, a sparse block filtered by
anything but its own values, and ragged structures that differ.

The sparse block reduces in steps the reader can hold. One step turns the block and the
group codes into the kept triplets and each cell's present count, the stored entries plus
the implicit zeros the filter does not hide; `count` is that accounting alone. Each
reducer family then reads from it as its own method: `sum` and `mean` through the
group-indicator matmul, `any` and `all` through the scattered truths against the present
count, `min` and `max` through the scattered extremes with the implicit-zero correction.
The block route dispatches by operator to the family. Every grouped value is unchanged.

## Prior art

The compiled-operand validator and the select evaluator's mask check, which each judge a
compiled read against one rule in one place, and `reduce_lists` on the aggregate evaluator,
which dispatches by operator to one reducer per family.

## Acceptance criteria

- [x] A block operand breaking any of the five block rules is refused by one message
      naming the operand and the accepted shape; the refusal parametrizations in the
      AnnData group-step tests collapse to that message's fragment
- [x] A key breaking any of the three key shape rules is refused by one message naming
      the key and the accepted shape, on both engines where the rule applies
- [x] The foreign-group, filter-reach, sparse-block-filter, and ragged-structure refusals
      keep their messages and their tests
- [x] The sparse reducer is an accounting step and one method per reducer family, each
      under forty lines, dispatched by operator
- [x] Every grouped relation's rows, columns, order, dtypes, and identities are unchanged
- [x] Unused message constants are deleted from the query exception module

## Comments

- 2026-11-12: The key rule reads "a flat, non-floating column", but a ragged key is
  accepted (it groups at record grain), so the predicate refuses a block, not a ragged
  read: the accepted key holds one value or one list of values per row. The message says
  so. The frame engine's geometry-key refusal is kept, since it is not one of the three
  shape rules. The block message names the plan's first block, which under the one-block
  rule is the block the second one sits beside, where the old message named the second.
- 2026-11-12: Deleted the seven shape messages these rules replaced. `QueryMaskError`'s two
  messages are also unused, since before this branch, but the class is exported and still
  named in `query`'s raises; it is left for a ticket on the mask path.
