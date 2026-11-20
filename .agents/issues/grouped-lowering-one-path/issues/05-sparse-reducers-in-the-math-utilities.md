# 05: The sparse reducers are seven functions in the math utilities behind a third table

**Status:** Done

## Parent

The grouped-lowering-one-path spec, `spec.md` in this feature directory. Its sections "The
arithmetic moves to the math utilities" and "One reduction path, chosen by storage on the
aggregate evaluator" hold the decisions this ticket implements.

## What to build

A grouped reduction of a sparse block is a lookup in a reducer table on the aggregate
evaluator, and the arithmetic behind each entry is a plain function over arrays in the
math utilities. A sparse block is still never densified, and every grouped relation is
unchanged.

Today the sparse reducers are methods on the group evaluator: one accounting step that
always computes every count, and three methods that each serve two operators. The numpy
and awkward reducer tables on the aggregate evaluator hold library functions; the sparse
reducers are the first reducers the package implements itself.

After the change:

- The math utilities hold seven functions, one per operator, with one call signature: the
  block as stored, each row's group code, the number of groups, and an optional
  predicate that is true for a stored value that is present.
- There is no shared accounting pass in front of them. A plan accepts one block with one
  reducer, so no result is shared between reducers, and each function computes only what
  it needs. Private helpers for the kept stored values, the present counts, and the
  implicit zeros may be shared between them.
- The functions take no aggregate operator, and the math utilities import no sidus
  module.
- A third table on the aggregate evaluator, beside the numpy and the awkward ones, maps
  each of the seven operators to its function. The group step's sparse branch becomes a
  lookup in it, and the sparse methods leave the group evaluator.
- The backend composes the predicate from the missing-value rule, under which a stored
  `NaN` is absent, and from the filter's value predicate when the plan has one. The math
  functions apply no missing-value rule of their own.
- The math utilities' module docstring names grouped reductions among what the module
  holds.

The functions' contract is today's behaviour:

- A row whose group code is `-1` belongs to no group.
- An implicit zero is a present value equal to zero, unless the predicate rejects zero.
- A stored value the predicate rejects is absent: it is neither a value nor a zero.
- `count` is the number of present entries in each group and column.
- `sum` adds the present entries, a floating block in `float64` and any other in `int64`.
  A cell with no present entry is `0`.
- `mean` is the sum over the present count. A cell with no present entry is `NaN`.
- `any` is whether a present entry is true, and `all` whether every present entry is
  true, an implicit zero being false. A cell with no present entry is `False` for both.
- `min` and `max` range over the present entries, zero among them when an implicit zero
  is present. A cell with no present entry is `NaN`.
- Each result has one row per group and one column per block column.

The dense block and every other read still take the route they take today. Ticket 06
replaces that route.

## Blocked by

- 03: A dense block's hidden entries are masked where the block is read. The hiding
  attribute needs its one contract before it becomes the predicate these functions take.

## Prior art

The numpy and awkward reducer tables on the aggregate evaluator, which hold one entry per
operator, each called the same way. The dense per-label mean the math utilities already
hold is the neighbouring function over arrays. For the tests, the one-class-per-function
layout of the math utilities' tests.

## Acceptance criteria

- [x] The math utilities hold seven sparse reducers, one per operator, with one call
      signature, and each meets the contract above
- [x] `sum` and `any` build no present count, and no function runs an accounting pass
      whose result it does not read
- [x] The math utilities import no sidus module, and no function there takes an aggregate
      operator
- [x] A third table on the aggregate evaluator maps each of the seven operators to its
      function, and the group step reduces a sparse block through it
- [x] The predicate the backend hands over is composed from the missing-value rule and the
      filter's value predicate, and the group evaluator holds no sparse reducer
- [x] One parametrized test at the math utilities runs the seven reducers over a small
      sparse matrix that holds an implicit zero, a stored value the predicate rejects, a
      group with no present entry, and a row that names no group; it runs with no
      predicate, with a predicate that rejects zero, and with one that keeps zero
- [x] A second case pins that `sum` and `mean` of a `float32` block accumulate in
      `float64`
- [x] Every case at the math utilities runs under the densify guard the testing package
      exports, and its expected values come from worked arithmetic
- [x] The three grouped test classes on the AnnData engine stay green unchanged
- [x] The math utilities' module docstring names grouped reductions

## Skills

sidus-dataflow-management, codebase-design, sidus-pytest-conventions, sidus-documentation

## Comments

- The group evaluator's sparse filter attribute is now `keeps`, true for a stored value the
  filter keeps, and `_GroupEvaluator._present` composes it with the missing-value rule
  into the predicate the reducers take. The compiler's `_hiding_rule` is `_keeping_rule`.
- The reducers share one private class, `_GroupedEntries`, that converts the block to its
  grouped stored entries once.
- Left as today's behaviour, from the science review: a non-canonical block with duplicate
  stored entries is not merged first, and a group code array narrower than `intp` can
  overflow the flattened cell index. Neither is reached from the engine, whose codes are
  `int64` from `pd.factorize` and whose blocks are canonical.
