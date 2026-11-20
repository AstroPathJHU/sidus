# The AnnData group step runs one path and its arithmetic lives in the math utilities

Status: ready-for-agent

Synthesized 2026-11-19 from a review of the grouped lowering on the `query-groupby` branch
with Ben. It follows the grouped-lowering-trim spec, which is Done, and revises two of its
decisions: the row route and the block route (its ticket 07) and the sparse accounting
step with one method per reducer family (its ticket 09).

## Problem Statement

As the maintainer of the query module I cannot follow one grouped plan through the AnnData
backend without moving between five owners: the compiler, the group evaluator, the select
evaluator, the store, and the shared group-step module. Control passes between the
compiler and the group evaluator several times before a grouped relation comes out.

Four things make the path hard to read:

- The compiler holds the group step's run-time body. For every other node the compiler
  lowers the node to a read and an evaluator gives the read its run-time meaning.
- The group evaluator is three things at once: the plan's compiled state, its validation,
  and about 230 lines of array arithmetic that knows nothing about a plan. Its tests
  already reach past it to call that arithmetic directly.
- The same decision is made in several places. The filter reaches the operands in three
  places. The block's hiding rule is one attribute that is called with the table for a
  dense block and with stored values for a sparse one. The row route and the block route
  are named as two paths, but a flat read and a dense block take the same steps, and the
  real difference is whether the operand is sparse. The block's position, the plan's
  reductions, an operand's output column names, and a spanning block's orientation on a
  `var` plan are each derived two or three times.
- Arithmetic the package writes itself has no stated home. The evaluators' reducer tables
  hold library functions, and the sparse reducers, the first reducers the package had to
  implement, landed as methods on an evaluator. I expect to add reducers and cannot tell
  where the next one's arithmetic goes.

Separately, a grouped block wider than about a hundred columns is written into the
grouped relation one column at a time, and so are the reduced columns of a plan with an
explicit group sequence. pandas warns about a frame built that way, and the test suite
turns warnings into errors. No test has a block that wide, so the warning has not been
seen.

Every grouped relation the backend returns today is correct.

## Solution

A grouped plan takes one path through the AnnData backend, and each owner on it does one
job. Nothing an accepted plan returns changes.

- The compiler lowers the plan's keys, operands, and filter to reads and builds the group
  evaluator.
- The group evaluator holds the plan's compiled state, judges it, and runs the group step
  from the filter to the finished grouped relation.
- The aggregate evaluator chooses the reducer for an operand's storage, by group as it
  already does ungrouped, through tables keyed by operator. A third table holds the
  sparse reducers.
- Arithmetic the package implements itself lives in the math utilities as plain functions
  over arrays: the seven sparse reducers and the function that nests a read by group.
- The missing-value rules live in the tables utilities.
- The groups are numbered by the pandas grouping the frame engine already uses.
- The grouped relation's reduced columns are built once, at any width.

## User Stories

1. As a package maintainer, I want the group step's run-time body on the group evaluator,
   so that the compiler lowers nodes and holds no run-time logic, as it does for every
   other node.
2. As a package maintainer, I want to read a grouped plan's execution top to bottom in one
   method, so that I can follow the filter, the reads, the grain, the group numbering,
   the reduction, and the finishing without moving between classes.
3. As a package maintainer, I want the compiler's grouped lowering to build the
   evaluator, have it validate, and return, so that lowering and running are separate
   and each is short.
4. As a package maintainer, I want one reduction path for a flat read, a ragged read, and
   a dense block, so that the row route and the block route stop being two names for the
   same steps.
5. As a package maintainer, I want the choice of reducer for an operand's storage made in
   one place, on the aggregate evaluator, so that a grouped and an ungrouped reduction
   choose their reducer the same way.
6. As a package maintainer adding a reducer, I want each storage form's reducers listed
   in a table keyed by operator, so that a new operator is one entry per table and a
   missing entry is visible in the table.
7. As a package maintainer, I want arithmetic the package implements itself to live in
   the math utilities, so that an evaluator dispatches and owns no arithmetic.
8. As a package maintainer, I want the math utilities to import no sidus module and no
   query vocabulary, so that plotting, preprocessing, and clustering keep importing a
   leaf module.
9. As an author of another subpackage, I want the grouped reductions of a sparse matrix
   available as plain functions over arrays, so that I can reuse them without importing
   the query module.
10. As a query author over a large sparse table, I want a grouped `sum` or `any` of a
    sparse block to do only the work that reducer needs, so that it does not compute
    counts it never reads.
11. As a query author, I want a sparse block never densified by a grouped plan, under an
    alias as bare, so that the scale guarantee holds as it does today.
12. As a package maintainer, I want the block's hiding rule to have one meaning, a
    predicate on a sparse block's stored values, so that one attribute is not called with
    a table in one place and with values in another.
13. As a package maintainer, I want a dense block's hidden entries masked where the block
    is read, as the ungrouped select masks them, so that the group step has no dense
    hiding branch and the table is not passed down to the reduction.
14. As a package maintainer, I want a spanning block on a `var` plan oriented in one
    place, so that a read, a computed block, and a hidden block cannot be oriented
    differently.
15. As a package maintainer, I want the block's position, the plan's reductions, and an
    operand's output column names each derived once, so that two derivations cannot
    drift apart.
16. As a package maintainer, I want the missing-value rules in the tables utilities
    beside the awkward helpers the store already imports from there, so that the rules
    are importable without the query backend.
17. As a package maintainer, I want the groups numbered by the pandas grouping the frame
    engine already uses, so that both engines share one meaning of a row whose key is
    missing and the hand-written numbering goes.
18. As a package maintainer, I want the group evaluator to keep the adapter that turns a
    read into the members it contributes, so that the query's missing-value rule and its
    presence-only reading of a string column stay in the backend.
19. As a backend author, I want the shared group-step module to hold only what both
    engines share, so that arithmetic only the AnnData engine uses does not land there.
20. As a query author, I want a grouped block of any width returned without a pandas
    performance warning, so that a panel of several hundred or several thousand features
    groups cleanly.
21. As a query author, I want an explicit group sequence over a wide grouped relation
    finished without that warning, on either engine, so that listing my groups does not
    change what I see.
22. As a query author, I want every refusal to keep its message and the point at which it
    fires, so that a plan refused today is refused the same way.
23. As a package maintainer, I want every grouped relation unchanged across this work, so
    that the existing grouped tests through the engines and the coordinator are the
    regression net.
24. As a test author, I want the sparse reducers' full matrix tested at the functions
    that own it, so that a reducer defect fails one test beside its cause.
25. As a test author, I want the engine's sparse cases cut to what the engine adds once
    the math functions own the matrix, so that a change to one reducer does not turn
    tests red at two layers.
26. As a test author, I want each pin the engine module drops named with the test that
    now holds it, so that no behaviour loses its only test during the trim.

## Implementation Decisions

### Owners after the change

| Owner | Holds |
|---|---|
| The AnnData compiler | Lowers the keys, the operands, and the filter to reads; builds the group evaluator; builds the sparse value predicate from the filter |
| The group evaluator | The plan's compiled state, its validation, and the group step; the adapter from a read to its members; the record-grain helpers |
| The aggregate evaluator | The numpy, awkward, and sparse reducer tables; the list reducer; the choice of reducer by storage, ungrouped and by group |
| The math utilities | The seven sparse reducers; the function that nests a read by group |
| The tables utilities | The missing-value rules |
| The shared group-step module | What both engines share, as today: the key refusal, the key compile, and the finishing step |
| pandas | The group numbering, on the condition stated below |

### The group step moves to the group evaluator

- The run-time body the compiler's grouped lowering builds today as a closure becomes a
  method on the group evaluator. In order, it restricts to the rows a flat filter keeps,
  reads the keys and the operands, checks the ragged structures, cuts the records a
  ragged filter drops, brings the reads to record grain under a ragged key, numbers the
  groups, reduces each operand, assembles the grouped relation, and finishes it.
- The facts that body derives from the plan are set when the evaluator is built: each
  key's output label, the key that sets the record grain, whether the filter drops rows
  or cuts records, and each reduced column's operator.
- The compiler's grouped lowering builds the evaluator from the key reads, the operand
  reads, and the compiled filter, has it validate, and returns an artifact whose
  executable is the evaluator's step. The grouping clause still lowers under
  `compile_groupby`, and the key refusals stay where they are.
- The group evaluator stays the one evaluator with state, built once per grouped plan, as
  the trim spec's ticket 08 decided.
- The block's position is found once and the plan's reductions are listed once. One
  helper returns an operand's output column names, its label or the block's names, and
  the reducers mapping, the block acceptance, and the assembly all read it.
- Prior art: the frame engine's grouped lowering, which has the same outline of keys,
  operands, filter, group step, and finish.

### The filter reaches a read where the read is made

- A flat filter drops rows before any read, through the kept rows, in the step. This is
  unchanged.
- A ragged filter cuts records from each read after it runs, in the step. This is
  unchanged.
- A block filter over a dense block is folded into the operand's compiled read: the read
  returns the block masked where the filter does not keep an entry. It is the rule the
  ungrouped select already applies to a spanning or wide filter. The group step then has
  no dense hiding branch, and the table is no longer passed down to the reduction.
- A block filter over a sparse block read by its address stays a predicate on the block's
  stored values. The compiler builds it from the filter as it does today, from
  comparisons of the block's own values with literals under any connective, and the
  refusal of a filter that reads anything else keeps its message. This predicate is the
  evaluator's one hiding attribute, with one contract.
- The predicate handed to the sparse reducers is true for a stored value that is present.
  The backend composes it from the missing-value rule, under which a stored `NaN` is
  absent, and from the filter's value predicate when the plan has one. Evaluated at
  zero, it decides whether the block's implicit zeros are present. The math functions
  therefore apply no missing-value rule of their own.
- A spanning block on a `var` plan is oriented in one place, whether the block is read by
  its address, computed, or hidden.

### One reduction path, chosen by storage on the aggregate evaluator

- The row route, the block route, and the dispatch between them go. For each operand the
  step brings the read to record grain when a ragged key sets the grain, adapts the read
  to its members, and asks the aggregate evaluator to reduce it by group. A block never
  takes part under a ragged key, which the validation already refuses.
- The aggregate evaluator gains a grouped entry beside its ungrouped one. Given an
  operand's values, each row's group code, the number of groups, the operator, and the
  predicate, it reduces a sparse block through the sparse table and nests every other
  read by group and reduces it with the list reducer the ungrouped ragged path uses.
  This is the one place a grouped operand's storage is tested, and it is the same kind
  of test the ungrouped entry makes for a ragged read.
- A third table sits beside the numpy and the awkward tables. It maps each of the seven
  operators to its sparse reducer, and every entry is called the same way: with the block
  as stored, each row's group code, the number of groups, and the predicate.
- The list reducer stays on the aggregate evaluator. It is a table lookup and the
  identity fill, not arithmetic.
- The adapter from a read to its members passes a sparse block through as stored, so the
  step does not test storage itself.

### The arithmetic moves to the math utilities

- The sparse reducers become seven functions, one per operator, with one call signature.
  There is no shared accounting pass in front of them: a plan accepts one block with one
  reducer, so no result is shared between reducers, and each function computes only what
  it needs. Private helpers for the kept stored values, the present counts, and the
  implicit zeros may be shared between them.
- The functions take no aggregate operator. The table on the aggregate evaluator maps
  operators to functions, so the math utilities import no query vocabulary and no sidus
  module.
- Their contract is today's behaviour, stated once:
  - A row whose group code is `-1` belongs to no group.
  - An implicit zero is a present value equal to zero, unless the predicate rejects zero.
  - A stored value the predicate rejects is absent: it is neither a value nor a zero.
  - `count` is the number of present entries in each group and column.
  - `sum` adds the present entries, a floating block in `float64` and any other in
    `int64`. A cell with no present entry is `0`.
  - `mean` is the sum over the present count. A cell with no present entry is `NaN`.
  - `any` is whether a present entry is true, and `all` whether every present entry is
    true, an implicit zero being false. A cell with no present entry is `False` for both.
  - `min` and `max` range over the present entries, zero among them when an implicit
    zero is present. A cell with no present entry is `NaN`.
  - The block is never densified, and each result has one row per group and one column
    per block column.
- The function that nests a read by group moves beside them. It takes a read already
  expressed as members, a masked array of one or two dimensions or a ragged array whose
  missing records are `None`, with each row's group code and the number of groups. It
  returns the nested array whose first axis is the group and whose second is the group's
  members in code order. A row with code `-1` is dropped, a ragged read pools its
  records, a block's member is its row of columns, and a group with no member is an
  empty list.
- The adapter from a read to its members stays on the group evaluator. It applies the
  missing-value rule, widens a floating read to `float64`, and reads a string or
  categorical column as presence alone. That is query meaning, not arithmetic.
- The record-grain helpers stay on the group evaluator. They shape reads and reduce
  nothing.
- None of this goes to the shared group-step module, which holds what both engines share.
- The math utilities' module docstring names grouped reductions among what the module
  holds.

### The missing-value rules move to the tables utilities

- The four rules, which find missing entries, fill them, make chosen entries missing, and
  turn a mask into a plain selection, move unchanged in name and behaviour to the tables
  utilities, beside the awkward helpers the store already imports from there. The store
  and the backend import them from there.
- The store's module docstring no longer says the rule lives in the store, and the
  tables utilities' docstring says it lives there.
- The math utilities do not import the rules.
- ADR-0004 and ADR-0011 are unchanged. They decide what the rule means, not which module
  holds it, and the `is_missing` spelling ADR-0011 names is a query spelling, not this
  function.

### The groups are numbered by pandas

- The hand-written numbering of the groups is replaced by pandas' own group numbering
  over a frame of the key reads, with the options the frame engine's group step uses:
  groups in first-seen order, only observed categories, and a row with any key missing
  naming no group. The key relation is each group's first row in code order, each key
  column keeping its source dtype and its categories.
- The condition is that the three grouped test classes on the AnnData engine stay green
  unchanged. The replacement was checked on pandas 3.0.5 for three key shapes only: a
  composite of a categorical and an integer key with one missing component, a nullable
  integer key, and a nullable string key. The codes, the order, the categories, and the
  dtypes matched, with a missing key numbered `NaN` where the function gives `-1`.
- If any grouped engine test would have to change, the function is kept unchanged and
  moves to the general utilities module with its direct test.
- Either way the group evaluator no longer owns the numbering.
- Two details the replacement has to hold. A key read by the axis index's name arrives as
  a series indexed by the kept positions, and it groups by its values. Under a ragged
  key every key read arrives at record grain as a nullable array.

### The grouped relation is assembled once

- Today the block's reduced columns are assigned to the key relation as a
  two-dimensional array under a list of new column names, and the finishing step writes
  each reduced column of a listed plan in a loop. In pandas 3.0.5 both insert one column
  per name, and pandas raises a performance warning once a frame holds more than 100
  blocks that are not extension arrays. This was read from the pandas source and has not
  been run.
- The work on this starts with a test that fails on the current code. If the test does
  not fail, the reading is wrong, and the ticket closes with a comment that says so.
- The group step collects each operand's reduced columns under their names, builds the
  reduced part of the relation once, and joins it to the key relation.
- The finishing step, in the shared group-step module, builds a listed plan's reduced
  columns in one construction. Both engines reach it, and the frame engine's grouped
  relations are unchanged.

### What does not change

- The two reducers: a read that can nest is nested by group and reduced by the list
  reducer, and a sparse block is reduced from its stored triplets.
- The select lowering's dispatch on whether the plan groups, and the group evaluator's
  reuse of the select evaluator's check of what a filter reaches.
- Every refusal, its message, and the point at which it fires, including the ragged
  structure check at the step's first read.
- The grouping clause's lowering and the key refusals.
- The `operator` and `reads` fields on the compiled artifact.
- A sparse block filtered on its own values, which is what lets a plan count the cells
  that express a feature, or take a mean among them, without densifying the matrix.

### Order of work

Each step leaves the grouped tests green, and the first is independent of the rest.

1. The grouped relation is assembled once.
2. The group step moves to the group evaluator.
3. A dense block's hiding folds into its read, and the hiding attribute takes one
   contract.
4. The missing-value rules move to the tables utilities.
5. The sparse reducers and the nesting function move to the math utilities, the
   aggregate evaluator gains the third table and the grouped entry, and the two routes
   go.
6. The groups are numbered by pandas.
7. The engine's sparse cases are cut to what the engine adds.

## Testing Decisions

A good test here states a behaviour through an interface and takes its expected value
from worked arithmetic over a small fixture, never from running the code. The seams below
were agreed with Ben on 2026-11-19.

- **The AnnData engine's data form and compile.** The three grouped test classes are the
  regression net and stay green unchanged through steps 1 to 6. The seam gains one case
  in step 1: a grouped block wider than 100 columns returns its grouped relation with no
  warning, which under the suite's warnings-as-errors rule the plain call asserts. The
  table for it needs many features and few rows.
- **The math utilities' grouped reductions.** This seam owns the sparse reducers' matrix.
  One parametrized test runs the seven reducers over a small sparse matrix that holds an
  implicit zero, a stored value the predicate rejects, a group with no present entry,
  and a row that names no group. It runs with no predicate, with a predicate that
  rejects zero, and with one that keeps zero. A second case pins that `sum` and `mean`
  of a `float32` block accumulate in `float64`. Every case runs under the densify guard
  the testing package exports. The nesting function takes the nesting cases from the
  engine module's direct-call class: a flat masked read, a pooled ragged read, and a
  block, with one row that names no group and one group left empty. Prior art: the
  one-class-per-function layout of the math utilities' tests.
- **The finishing step in the shared group-step module.** One case: an explicit group
  sequence over a relation with more than 100 reduced columns finishes with no warning,
  an absent listed group taking each column's identity. Prior art: its existing class.
- **The missing-value rules.** Their test class moves with them to the tables utilities'
  tests, unchanged.
- **The group numbering.** If pandas replaces the function, its direct test is deleted,
  since it would re-prove pandas. Under the fallback the test moves with the function.
- **The trim, step 7.** It runs through the `consolidate-tests` skill once the math seam
  holds the matrix. The engine keeps what the engine adds for a sparse block: the block
  reaches the sparse reducers without being densified, bare and aliased; it takes its
  column names and its orientation; a filter on its own values lowers to the predicate;
  and a filter on another store is refused. Every pin the engine module drops is named
  in the ticket with the test that now holds it.
- **Pins that have no engine test today.** Two behaviours are held only by the direct
  calls that go away, and each gets an engine case before its direct test is removed: a
  grouped `count` of a string column counts its present entries, and composite keys take
  first-seen order when the plan asks for it. The implementer confirms both while
  accounting for the pins.
- The frame engine's grouped class and the coordinator's joined grouped tests stay green
  unchanged. They are the regression net for the finishing step.
- The covering scope is the query test package, the handlers' query tests, and the
  utilities tests for the math and the tables modules.

## Out of Scope

- The frame engine's grouped lowering, beyond the finishing step it shares.
- Any change to a grouped relation's rows, columns, order, dtypes, or identities, and any
  change to a refusal's message.
- New reducers.
- Merging the three reducer tables into one table with an entry per storage form.
- The dense per-label mean the math utilities already hold for clustering, including the
  dtype it accumulates in. It becomes a neighbour of the new functions and is not
  touched.
- Ungrouped reductions over a sparse matrix, which densify today and still will.
- The `operator` and `reads` fields on the compiled artifact.
- The handlers' grouped special case.
- The public query documentation.

## Further Notes

- This spec revises two decisions of the grouped-lowering-trim spec and leaves that spec
  as it is. Its ticket 07 gave the group step a row route and a block route; here the
  one fork is the operand's storage, made on the aggregate evaluator. Its ticket 09 gave
  the sparse block one accounting step and one method per reducer family; here it is one
  function per operator, each with the same signature, in the math utilities.
- The glossary's entry for the group step stays accurate, and no ADR changes. ADR-0012
  and ADR-0013 are untouched.
- Three claims in this spec come from reading and have not been run: the performance
  warning on a wide block, that `sum` and `any` of a sparse block pay for two passes
  whose results they do not read, and, beyond the three key shapes above, that pandas'
  group numbering matches the function.
- Sizes, estimated from reading and not measured: the group evaluator goes from 366 lines
  to about 150, and the AnnData backend module from 1,366 to about 1,100.
- The sparse value predicate is still built in the compiler, because building it walks
  the filter's nodes.
- A reducer added later is one function in the math utilities for each storage form the
  package has to implement itself, and one entry in each table.
- The testing package's table builder allocates dense pairwise arrays by default, the
  square of the row count and the square of the feature count. A probe that built
  200,000 rows with it during this review exhausted the machine's memory before the
  engine ran. Tests and probes for this work keep the row count small or pass their own
  pairwise arrays.
