# 08: The engine's sparse cases are cut to what the engine adds

**Status:** ready-for-agent

## Parent

The grouped-lowering-one-path spec, `spec.md` in this feature directory. Its Testing
Decisions, under "The trim, step 7", hold the decisions this ticket implements.

## What to build

A change to one sparse reducer turns one test red, beside the reducer, and not a second
test at the engine. No behaviour loses its only test.

After tickets 05 and 06 the math utilities' tests hold the sparse reducers' full matrix:
the seven reducers, the implicit zeros, a predicate that hides zero or keeps it, a group
with no present entry, and the `float64` accumulation. The grouped block class on the
AnnData engine still runs much of that matrix through the engine, once for a dense store
and once for a sparse one.

Consolidate the grouped test classes of the AnnData engine's test module through the
`consolidate-tests` skill. For a sparse block the engine keeps what the engine adds:

- The block reaches the sparse reducers without being densified, bare and under an alias.
- The block takes its column names and its orientation, on an `obs` plan and a `var`
  plan.
- A filter on the block's own values lowers to the predicate.
- A filter on another store is refused.

The dense cases stay as they are: a dense block is reduced by nesting and the list
reducer, which is reached only through the engine.

Record the pin accounting in a comment on this ticket: each pin the engine module drops,
named with the test at the math utilities that now holds it.

## Blocked by

- 04: The missing-value rules live in the tables utilities.
- 05: The sparse reducers are seven functions in the math utilities behind a third table.
- 06: One reduction path replaces the row route and the block route.
- 07: The groups are numbered by pandas.
- 09: The group step is a composition of named steps, built from the plan's reads alone.

The grouped test classes are the regression net for every move in tickets 01 to 07 and in
ticket 09, so they are cut only after the last move has landed.

## Prior art

None.

## Acceptance criteria

- [ ] Every sparse parametrization in the engine's grouped block class is either kept as
      one of the four engine behaviours above or dropped
- [ ] Each dropped pin is named in a comment on this ticket with the test at the math
      utilities that now holds it, and no dropped pin is without a holder
- [ ] The dense cases of the grouped test classes are unchanged
- [ ] The engine still pins that a sparse block is not densified, bare and aliased, under
      the densify guard
- [ ] The query test package and the utilities tests for the math and the tables modules
      stay green

## Skills

consolidate-tests, sidus-pytest-conventions
