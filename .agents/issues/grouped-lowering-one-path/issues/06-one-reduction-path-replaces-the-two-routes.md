# 06: One reduction path replaces the row route and the block route

**Status:** Done

## Parent

The grouped-lowering-one-path spec, `spec.md` in this feature directory. Its sections "One
reduction path, chosen by storage on the aggregate evaluator" and "The arithmetic moves to
the math utilities" hold the decisions this ticket implements.

## What to build

Every grouped operand is reduced through one entry on the aggregate evaluator, which
chooses the reducer by the operand's storage. The row route and the block route go. Every
grouped relation is unchanged.

Today the group step sends each operand to a row route or a block route. A flat read and
a dense block take the same steps on those routes, nesting by group and then the list
reducer, so the real difference is whether the operand is sparse. The function that nests
a read by group is a method on the group evaluator, and its tests call it there directly.

After the change:

- For each operand the group step brings the read to record grain when a ragged key sets
  the grain, adapts the read to its members, and asks the aggregate evaluator to reduce
  it by group.
- The aggregate evaluator gains a grouped entry beside its ungrouped one. Given an
  operand's values, each row's group code, the number of groups, the operator, and the
  predicate, it reduces a sparse block through the sparse table and nests every other
  read by group and reduces it with the list reducer. This is the one place a grouped
  operand's storage is tested.
- The function that nests a read by group moves to the math utilities. It takes a read
  already expressed as members, a masked array of one or two dimensions or a ragged
  array whose missing records are `None`, with each row's group code and the number of
  groups. It returns the nested array whose first axis is the group and whose second is
  the group's members in code order. A row with code `-1` is dropped, a ragged read
  pools its records, a block's member is its row of columns, and a group with no member
  is an empty list. It imports no sidus module.
- The adapter from a read to its members stays on the group evaluator. It applies the
  missing-value rule, widens a floating read to `float64`, and reads a string or
  categorical column as presence alone. It passes a sparse block through as stored, so
  the step does not test storage itself.
- The record-grain helpers stay on the group evaluator, and the list reducer stays on the
  aggregate evaluator.

The tests follow the code. The nesting cases, a flat masked read, a pooled ragged read,
and a block, with one row that names no group and one group left empty, move to the math
utilities' tests. The direct calls that pin the adapter go, because the engine already
pins a nullable read and the `float64` widening. One adapter behaviour has no engine test
today: a grouped `count` of a string column counts its present entries. Add that engine
case first, with its expected value worked from the fixture, and confirm it passes on the
current code before removing the direct call that holds it.

## Blocked by

- 01: A wide grouped relation is assembled in one construction. This ticket rewrites the
  loop over operands that assembly sits in.
- 02: The group step runs on the group evaluator. The step this ticket changes lives
  there.
- 05: The sparse reducers are seven functions in the math utilities behind a third table.
  The grouped entry reduces a sparse block through that table.

## Prior art

The aggregate evaluator's ungrouped entry, which tests a read's storage once and reduces
a ragged read with the list reducer.

## Acceptance criteria

- [ ] An engine case pins that a grouped `count` of a string column with a missing entry
      counts its present entries, and passes on the current code before any source changes
- [ ] The aggregate evaluator's grouped entry reduces a sparse block through the sparse
      table and every other read by nesting it and applying the list reducer, and it is
      the only place a grouped operand's storage is tested
- [ ] The row route, the block route, and the dispatch between them are gone; the group
      step has one loop over the operands
- [ ] The nesting function sits in the math utilities, meets the contract above, and
      imports no sidus module
- [ ] The adapter from a read to its members and the record-grain helpers remain on the
      group evaluator, and the adapter passes a sparse block through as stored
- [ ] The nesting cases sit in the math utilities' tests, and no test calls the group
      evaluator's nesting or its adapter directly
- [ ] The three grouped test classes on the AnnData engine stay green, unchanged apart
      from the added case
- [ ] The docstrings of the group evaluator, the aggregate evaluator, and the nesting
      function describe what each now does

## Skills

sidus-dataflow-management, codebase-design, sidus-pytest-conventions, sidus-documentation

## Comments

- Review found that the adapter dropped the `Series` unwrap the old nesting made first, so
  a grouped `count` of the obs index, read by name as a string `Series`, raised. The
  adapter unwraps a `Series` again, and a second engine case beside the string count,
  `index-count`, pins it; it failed before the fix.
