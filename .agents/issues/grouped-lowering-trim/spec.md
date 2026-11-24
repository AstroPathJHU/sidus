# The grouped lowering reads the table side ungrouped and validates once

Status: Done

Synthesized 2026-11-10 from a review of the grouped lowering committed on the
`query-groupby` branch with Ben. Assumes the move of the finishing step and the key dtype
refusal into a shared group-step module, the reduced dtype rule onto the aggregate
operator, and the key codes onto the AnnData group evaluator, which lands separately.

## Problem Statement

As the maintainer of the query module I read the grouped lowering and cannot tell which of
it carries behavior and which is scaffolding. The AnnData backend's grouped path grew by
roughly five hundred lines across ten private methods, each of which both lowers a read
and refuses a plan, and the one-block special case branches seven of them. Eleven refusal
messages are raised from seven places, each re-deriving the display name of the read it
names. A joined grouped plan takes a round trip: the coordinator builds a grouping clause
so the table engine can take it apart again, through a dedicated engine capability, a
dedicated compile path, and a flag on the participants compile, and hands back an
ungrouped frame that an ordinary projection would have produced. The result is a module
that is hard to follow and hard to change, while every grouped relation it returns is
correct.

## Solution

Two changes, neither of which alters what any accepted plan returns.

The coordinator reads a joined grouped plan's table side as an ordinary ungrouped
projection: the binding, the table-side keys under their labels, and each table-side
reduction's column under the reduction's label. The engine capability for reading
participants, its compile path, and the flag go away. The refusal of a non-flat
table-side participant becomes a general rule of the AnnData backend's projection, that a
projection of several columns holds flat reads and scalars only, refused before any read.
Today that case fails with a raw pandas or awkward error on every ungrouped plan.

The AnnData group step separates lowering from refusing and gives the block its own
reduction route. The participants compile, one validation pass refuses the first rule a
plan breaks, and the group step dispatches each operand to the row route or the block
route. The block carries its position, its column names, and its hiding rule as one
record. A run-time sparse refusal that no plan can reach is deleted. The grouping clause
lowers under its own compiler method, to the key reads, so every node kind the engines
group with lowers under its own name; and the ragged structure check moves from compile
time to the group step's first read, so a ragged participant is read once.

## User Stories

1. As a package maintainer, I want a joined grouped plan's table side read through the
   same projection path as an ungrouped joined plan, so that one read path serves both
   and the coordinator owns the side split alone.
2. As a package maintainer, I want the engine protocol to carry no capability that exists
   for one plan shape, so that a new backend implements the base protocol and nothing
   else to take part in a joined grouped plan.
3. As a query author, I want a projection of several columns that includes a block or a
   ragged read refused with a message naming the read and a remedy, so that I do not
   meet a pandas or awkward error about array dimensions.
4. As a package maintainer, I want every grouped refusal on the AnnData backend raised
   from one validation pass over the compiled participants, so that the rules read as a
   list and a new rule is one entry.
5. As a package maintainer, I want the display name of a read derived in one place, so
   that a message names a read the same way everywhere.
6. As a package maintainer, I want the group step to dispatch each operand to a row route
   or a block route, so that the block's handling is one path rather than a branch in
   every method the plan passes through.
7. As a package maintainer, I want the block's position, column names, and hiding rule
   held as one record, so that the participants carry one optional block rather than a
   dictionary, a flag, and a callable that are set or unset together.
8. As a query author, I want a bare column under an alias to read its sparse store sparse
   when it is the block of a grouped plan, so that the alias does not densify the matrix
   or pass a filter the bare column would refuse.
9. As a package maintainer, I want every grouped relation unchanged across this work, so
   that the existing grouped tests through the engines and the coordinator are the
   regression net.
10. As a backend author, I want the grouping clause to lower under the compiler method
    named for its node, to the key reads with the key refusals, so that the dispatch is
    honest over every node kind and a new engine finds the key lowering where the
    contract says it is.
11. As a query author over a large table, I want a grouped plan to read each ragged
    participant once, so that the structure check does not cost a full read before the
    plan runs.
12. As a query author, I want a reduction aliased to a grouping key's label refused when
    the plan is built, on every engine, so that no engine returns an ungrouped column
    under the key's name.

## Implementation Decisions

### The joined table side

- For a grouped joined plan the coordinator's annotation relation is the ungrouped
  projection of the binding key columns, then each table-side key aliased to its output
  label, then each table-side reduction's operand column aliased to the reduction's
  output label, filtered by the table-side conjuncts and restricted by sample and region
  as every annotation sub-plan is. It is read through the engine's ordinary data form.
  Everything after the read is unchanged: null bindings dropped, the grain rule checked,
  integer and boolean labels made nullable under `left`, the merge, and the post-merge
  rebuild of the plan over the annotated frame.
- The participants capability on the engine protocol, the engine method that reads
  participants, the compiler method that lowers them, the flag that compiles the table
  side of a joined plan, the helper that refuses a non-flat read across the join, and the
  joined non-flat message are deleted. The coordinator's table engine is typed by the base
  engine protocol again.
- The key refusals the participants path ran on the table side, a floating-point key and
  a listed group outside a categorical key's categories, are already run by the frame
  engine's group step after the merge, since the merged columns keep their dtypes; the
  existing coordinator test that checks a listed category after the merge pins this. A
  table-side key that is a metadata column of the other axis is refused by the existing
  lookup refusal, since such a column does not compile on the plan's axis. A table-side
  block or ragged read, key or operand, is refused by the projection rule below.
- The duplicate label refusal the participants path ran on the table side, a reduction
  aliased to a key's label, moves to its root: the plan's own shape validation, which
  already refuses a duplicate projection label and a reduction over a key, counts the
  grouping keys' output labels beside the projections' in that check. It fires at plan
  construction on every engine. Today the frame engine returns an ungrouped column under
  the key's name for such a plan, and only the AnnData side of a joined plan catches it.
  The engine-side duplicate block label refusal keeps the one case the engine alone can
  see, a block column repeating a key or a reduced label.
- The AnnData projection gains one rule: in a projection of several columns every read is
  flat, one value per row, or a scalar; a spanning, wide, or ragged read beside another
  column is refused at compile. A single projection of any shape is unchanged. The rule
  lives in the select lowering, where the projection is built, and not in the clause
  compile that the mask, subset-table, and restriction forms share: a subset table
  legitimately holds a layer beside metadata columns. The rule covers the joined grouped
  case because the binding key is always projected beside the participants. It pre-empts
  the pandas error about one-dimensional per-column arrays and the awkward error about
  irregular subarrays that the same projection raises today.
- The projection rule's message is written from what the select lowering knows, the
  shapes and the neighbors, not the plan role, so it reads right whether the read arrived
  as a projection or as a joined plan's table-side key. It leads with the fact and names
  the column the read sits beside, which for the joined case is the binding key, then
  gives the general remedy: "Cannot read %r, a %s read, beside %r in one relation: every
  column of a frame holds one value per row. Project it alone, or reduce it to one value
  per row first." A joined plan grouped by a table-side block is refused under either
  design and has no valid rewrite, so the remedy's misfit for that one plan is accepted.
- ADR 0013 states the non-flat table-side refusal "with the table-only grouped plan as
  the remedy". The behavior holds, refused before any read; the refusal is now the AnnData
  projection rule, covering table-side keys and operands alike, and the remedy the message
  names is the general one. The implementer appends one dated comment to the ADR recording
  both points, through the domain-modeling skill, and does not rewrite the decision.

### The AnnData group step

What the grouped path holds today and what becomes of each part:

| Today | Carries | Fate |
|---|---|---|
| The list reducer | Reduces each list of a nested read with the operator and the identity | Kept |
| Record counts, record broadcast, member coercion, regroup | The row route: broadcast to record grain under a ragged key, re-nest by group | Kept, behind one row-route method on the group evaluator |
| The sparse triplet reducer | The sparse block route | Kept, behind one block-route method that also handles a dense block |
| The key codes | Numbering the groups and the key relation | Kept on the group evaluator |
| The finishing step, the reduced dtype rule, the key dtype refusal | Order, identities, dtypes shared by both engines | Kept in the shared group-step module and on the aggregate operator |
| The block address read and the block names | Reading a spanning or wide store as stored and naming its columns | Kept on the store selector |
| The value-predicate construction | Reading a filter as a predicate on a sparse block's stored values | Kept, as the construction of the block record's hiding rule |
| The opposite-axis key check by name | The one refusal that must run before the key compiles, since compiling raises otherwise | Kept in the clause lowering |
| Block key, float key, foreign group | The key refusals | Kept with their messages, in the clause lowering beside the keys they judge |
| Block under ragged key, block alias, mixed axis of a wide store, one block, duplicate block label, sparse block filter, mask reach | The operand and filter refusals | Kept with their messages, moved into one validation pass |
| The ragged structure check | Refusing ragged participants whose list structures differ | Kept with its message, moved to the group step's first read |
| The key lowering | Compiling each key with its refusals | Becomes the compiler's `compile_groupby`, returning the key reads by key name |
| The operand lowering | Compiling an operand and swapping a block operand for its address read | Kept as lowering only; its refusals move to the pass |
| The six-field participants record | Key reads, operands, mask, block positions, hides flag, hiding callable | Becomes key reads, operands, mask, and one optional block record |
| The reducers helper | Each reduced label's operator, a block's per column | Becomes a derived mapping on the participants record |
| The hidden-entries closure | Complementing the mask, transposing on a var plan, and a run-time sparse refusal | Folds into the block record's hiding rule; the run-time refusal is deleted |
| Eight derivations of a read's display name | Naming a read in a message | One helper |
| The participants compile path, the across-join refusal, the joined flag | The joined table side | Deleted with the first part |

- The grouping clause lowers under the compiler method named for its node, on both
  engines. The method compiles each key, raises the key refusals (the opposite-axis check
  by name before the key compiles, then the block-key and the key-dtype rules over the
  compiled read), and returns an artifact that reads the keys by key name over the data
  it is handed. The select lowering calls it through the ordinary dispatch, so the
  compiler contract test's visitor descends into the clause. The keys carry no alias, so
  the reads are named by field; the group step relabels the key relation with the
  projection's labels, which only the plan knows.
- The group codes and a ragged key's record counts stay in the group step and are not
  part of the clause's artifact. They depend on what the clause does not own: the rows
  the filter keeps and, under a ragged filter, the records it cuts from each read after
  the read runs; and they are shared with every operand, the record counts broadcasting
  the operands to record grain. The step calls the clause's artifact over the kept rows,
  cuts the reads, numbers the groups once, and hands the codes to each operand's route.
- The ragged structure check moves from compile time to the group step's first read.
  Today it reads every ragged participant from the table at compile time to compare list
  structures, and the step reads them again. After the change the step compares the
  structures of the ragged reads it has just made and raises the same message when they
  differ, so each participant is read once. The refusal fires when the plan runs rather
  than when it compiles; it still fires before any group forms or any value is returned.
- One validator, a sibling of the existing compiled-operand validator and the select
  evaluator's mask check, runs once over the compiled participants and raises the first
  rule the plan breaks, in a fixed order: operands, then the mask's reach, then the
  block's filter. The key refusals fire earlier, in the clause lowering. Every message is
  unchanged. A plan breaking two rules may report a different one than today; the tests
  pin plans breaking one.
- The block record holds the block operand's position among the operands, its column
  names, and its hiding rule: nothing when the filter drops rows, the complement of the
  compiled mask over the block (transposed for a spanning mask on a var plan) when the
  filter hides entries of a dense block, and the value predicate when it hides entries of
  a sparse block. It is built at compile time. The run-time sparse refusal is deleted: a
  probe over a sparse matrix showed every compiled block read, a bare column, an alias,
  and a comparison, returns dense, and only the address read keeps the store sparse, so
  the compile-time check over the addressed block is the one place the refusal can fire.
- The block address read is chosen by the operand's base column under any alias, not by
  the operand's node type. Today an alias on the operand skips the address read, so a
  sparse matrix is densified and a filter the bare column refuses passes. After the
  change the aliased operand reads the store as stored and meets the same refusal.
- The group step body is three steps: read the keys and number the groups, dispatch each
  operand to its route, finish. The row route broadcasts to record grain under a ragged
  key, re-nests by group, and reduces. The block route masks hidden entries and re-nests a
  dense block, or reduces a sparse block from its triplets, and writes the block's
  columns.
- The spatial frame engine's grouped lowering changes only in that its key lowering moves
  under its `compile_groupby`, with the geometry-key and key-dtype refusals, and its
  group step reads the keys through that artifact.

## Testing Decisions

- The coordinator's `execute` over joined grouped plans is the regression net for the
  first part and stays green unchanged, with two exceptions. The test that reads the
  participants through the deleted engine method is deleted; its behavior, keys and
  operand reads under their labels one row per kept row, is the ungrouped projection the
  AnnData select evaluation already pins. The test that refuses a spanning table-side
  participant keeps its seam and matches the general message's fragment.
- The AnnData engine's compile and data form, in the select evaluation test class, owns
  the projection rule. One parametrized test pins a spanning, a wide, and a ragged read
  beside a flat column refused with the read and its neighbor named, and, as the deltas
  that stay allowed, a scalar reduction beside a flat column, a block projected alone,
  and a subset table holding a layer beside a metadata column. Prior art: the refusal
  parametrizations in that class.
- The plan's shape validation, in the expression test module's plan-shape cases, owns the
  key-label collision: a reduction aliased to a key's label is refused at construction
  with the duplicate-label message, beside the existing duplicate projection and
  reduction-over-a-key cases. Prior art: those cases.
- The three grouped test classes on the AnnData engine are the regression net for the
  second part and stay green unchanged, with two exceptions. The sparse block filter test
  gains the aliased operand as a second case. The ragged structure test executes the plan
  through the data form instead of compiling it, since the refusal now fires at the
  group step's first read; its message fragment is unchanged.
- The compiler contract test's visitor gains a method for the grouping clause that
  records the node and descends into its keys, and the depth-first expectation gains the
  clause and its key column after the projection. Both engines' structural pins, that
  every node kind has a matching method, hold as they are.
- The coordinator change reaches the handlers through the element handler's query, so the
  covering scope is the query test package and the handlers' query tests.

## Out of Scope

- The spatial frame engine's grouped lowering, beyond the move of its key lowering under
  `compile_groupby` described above.
- Any change to a grouped relation's rows, columns, order, dtypes, or identities, except
  the plan-shape refusal of a reduction aliased to a key's label, which today returns an
  ungrouped column on the frame engine.
- The public query documentation; its refusal list describes behavior that still holds.

## Further Notes

- The group codes could in principle lower with the clause, but every attempt to do so
  meets the ragged filter, which cuts records from each read after it runs, and the
  operands, which share the codes and the record counts. The split above, reads on the
  clause and codes on the step, is where the dependence lands; an implementer who finds
  the codes drifting into the clause's artifact should stop and re-read the decision.
- The handlers carry a grouped special case of their own: the element handler and the
  tables handler each detect a grouping among their elements, refuse a mixed selection or
  form, and concatenate the relations through one shared helper. The two detection
  blocks are alike. It is not engine work and is outside this spec; a later pass could
  give it one home.
- The relevant ADRs are 0012 (grouped reductions collapse rows and keep labeled axes) and
  0013 (a joined plan groups the annotated frame after the merge). Neither decision
  changes; 0013 takes the amendment comment above.

## Comments

- 2026-11-11 (ticket 04): The clause's artifact names its reads by key column, not by
  field as the implementation decisions say. Two distinct key columns can share a field,
  one field read from two stores and each projected under its own label. Such a plan is
  accepted, and before this work it returned one key column per label; naming the reads
  by field collapsed the two, raising on the AnnData engine and dropping a key on the
  frame engine. The rest of the decision holds: the keys carry no alias, only the plan
  knows the labels, and the group step applies them. Both engines' group-step tests pin
  the case.
- 2026-11-11 (ticket 06): The one display-name helper names a read by what it reads: its
  field, otherwise its store, with the primary matrix as `X`; an alias never renames a
  read. Every message template is unchanged, but the names quoted inside several
  refusals changed where the earlier derivations disagreed: the primary matrix reads
  `X` where some messages printed its store address, a layer reads as its store, and an
  aliased read is named by the read under the alias. No test pinned a changed name.
- 2026-11-11 (ticket 07): The structure check compares the reads the group step has just
  made, which under a flat filter are the kept rows. Ragged fields whose list structures
  differ only on rows the filter drops were refused at compile and are now accepted,
  pairing the kept records; keeping the refusal would need the whole-table read this
  move removes. The AnnData ragged group-step tests pin the case beside the unfiltered
  refusal.
- 2026-11-11 (review): Deleting the run-time sparse-block refusal from the group step rests
  on one premise: a compiled plan runs against the engine's table or a subset of it stored
  the same way. The block's hiding rule is chosen at compile from the engine's table, as
  are block names, key dtypes, and categories, while the block route chooses by the
  storage of the data it is handed; a table stored differently would fail with a raw numpy
  error. Every shipped caller (the coordinator, `Query`'s data, subset-table, and execute
  forms, and the handlers' query paths through them) runs the plan against the table the
  engine compiled it from. The premise is stated on `AnnDataCompiler`'s `table` argument.
- 2026-11-12 (tickets 08 and 09): Two tickets added after the first seven closed, from a
  review of what the trim left: the four module-private records the lowering carries
  (ticket 08) and the per-rule shape refusals and the one-piece sparse reducer (ticket
  09). The spec returns to ready-for-agent until both close.
- 2026-11-12 (tickets 08 and 09): The AnnData grouped lowering compiles its keys through
  the shared key function, not through `compile_groupby`, since its evaluator judges each
  key's read and the clause's artifact carries only the joined read; `compile_groupby`
  wraps the same function on both engines, and the frame engine's grouped lowering still
  dispatches to it. The key rule accepts a ragged key, so its one message names the
  accepted key as holding one value or one list per row. `QueryMaskError`'s two messages
  are unused but left, as the class is exported and named in `query`'s raises.
- 2026-11-12 (supersedes the first point above): The AnnData grouped lowering no longer
  bypasses `compile_groupby`. The clause's artifact carries each key's compiled read in a
  `reads` field on the shared compiled artifact. The evaluator holds that artifact, calls it
  for the key values in the group step, and judges the keys by `reads`, so the select
  lowering reaches the clause through the ordinary dispatch on both engines, as the
  implementation decisions state.
- 2026-11-20 (reverses the ticket 04 and ticket 06 comments): The grouping's keys carry
  their alias. `GroupBy.keys` accepts an aliased column, and the plan binds a projected
  key's alias onto its key as it is built, refusing a key labeled differently in the two
  clauses; so the grouping alone names its keys, `grouped_projections` is deleted, and
  neither engine nor the coordinator re-derives a key's label from the projection. The
  compiled artifact carries two labels mirroring the IR, `column_label` for the column's
  own and `label` for the alias, and one derived `output_label`, which names a read in
  output and in every message on both engines; the alias-blind `display_name` is
  deleted, so an aliased read is now named by its alias in a refusal.
