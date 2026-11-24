# The group step dispatches each operand to a row route or a block route

Type: build
Status: Done
Blocked by: 06
Skills: sidus-dataflow-management, sidus-pytest-conventions, codebase-design

## What to build

The AnnData group step body is three steps: read the keys through the clause's artifact
and number the groups, dispatch each operand to its route, finish. The row route is one
method on the group evaluator: it broadcasts to record grain under a ragged key, re-nests
by group, and reduces through the list reducer. The block route is one method: it masks
hidden entries and re-nests a dense block, or reduces a sparse block from its triplets,
and writes the block's columns. The one-block special case is one path rather than a
branch in every method the plan passes through.

The ragged structure check moves from compile time to the group step's first read. Today
it reads every ragged participant from the table at compile time to compare list
structures, and the step reads them again. After the change the step compares the
structures of the ragged reads it has just made and raises the same message when they
differ, so each participant is read once. The refusal fires when the plan runs rather
than when it compiles; it still fires before any group forms or any value is returned.

## Acceptance criteria

- [x] The group step reads keys and numbers groups, dispatches each operand to a row
      route or a block route, and finishes; no other method branches on the block
- [x] A ragged participant is read once per plan execution
- [x] Ragged participants whose list structures differ are refused at the step's first
      read with the unchanged message, before any group forms
- [x] The ragged structure test executes the plan through the data form instead of
      compiling it, its message fragment unchanged
- [x] The three grouped test classes on the AnnData engine stay green unchanged
- [x] Every grouped relation's rows, columns, order, dtypes, and identities are unchanged
