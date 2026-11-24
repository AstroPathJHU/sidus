# 03: A dense block's hidden entries are masked where the block is read

**Status:** Done

## Parent

The grouped-lowering-one-path spec, `spec.md` in this feature directory. Its section "The
filter reaches a read where the read is made" holds the decisions this ticket implements.

## What to build

The block's hiding rule has one meaning, a predicate on a sparse block's stored values,
and a dense block's hidden entries are masked by the block's own compiled read. Every
grouped relation and every refusal is unchanged.

Today the group evaluator holds one hiding attribute that is called two ways: with the
table, for a dense block, and with stored values, for a sparse one. The table is passed
down through the reduction only to feed the dense form. A spanning block on a `var` plan
is oriented in three places: where the store reads it, where a computed block is lowered,
and where the dense hiding rule is built.

After the change:

- Under a block filter, a dense block operand's compiled read returns the block masked
  where the filter does not keep an entry. It is the rule the ungrouped select already
  applies to a spanning or wide filter.
- The group step has no dense hiding branch, and the table is no longer passed down to
  the reduction.
- The hiding attribute holds only the sparse value predicate. The compiler builds it from
  the filter as it does today, from comparisons of the block's own values with literals
  under any connective. The refusal of a filter that reads a sparse block any other way
  keeps its message and still fires at compile.
- A spanning block on a `var` plan is oriented in one place, whether the block is read by
  its address, computed, or hidden.

One behaviour this ticket changes the code for has no test today: a `var` plan that groups
a dense spanning block under a filter on the block's own values. Pin it first, with
expected values worked from the fixture, and confirm the case passes on the current code
before changing any source.

A flat filter still drops rows before any read, and a ragged filter still cuts records
after the reads. Neither changes here.

## Blocked by

- 02: The group step runs on the group evaluator. Both tickets change how the compiler
  hands the operands, the filter, and the hiding rule to the evaluator.

## Prior art

The ungrouped select lowering, which masks the entries a spanning or wide filter does not
keep in the read it projects.

## Acceptance criteria

- [x] An engine case pins a `var` plan grouping a dense spanning block under a filter on
      the block's own values, with expected values worked from the fixture, and passes on
      the current code before any source changes
- [x] Under a block filter, a dense block operand's compiled read returns the block masked
      where the filter does not keep an entry
- [x] The group step has no branch that hides a dense block's entries, and the table is
      not passed to the reduction
- [x] The hiding attribute is called one way, with stored values, and is unset for every
      plan but a sparse block under a filter on its own values
- [x] A spanning block on a `var` plan is oriented in one place
- [x] The refusal of a sparse block filtered through another store keeps its message and
      fires at compile, for a bare and an aliased operand
- [x] The three grouped test classes on the AnnData engine stay green, unchanged apart
      from the added case
- [x] The docstrings that describe the hiding rule state its one contract

## Skills

sidus-dataflow-management, sidus-pytest-conventions, sidus-documentation

## Comments

- 2026-11-19, implementation: three decisions the ticket did not state.
  - The block's storage rides on its compiled read as `sparse`. With the dense fold, an
    unset hiding attribute no longer tells a dense block from a sparse one the filter
    cannot reach, so `validate` reads `sparse` for the refusal. The order of refusals is
    unchanged: block shape, the filter's reach, then the sparse block.
  - The operands still compile before the filter, so a plan with a bad operand and a bad
    filter reports what it reports today. The fold and the one transposition are
    therefore a second step, `_block_rows`, run once the filter has compiled. The store's
    by-address read returns the block as stored, with kept positions taken along the
    query axis as `data_from_table` takes them.
  - The ungrouped select and the fold share one masking rule,
    `_SelectEvaluator.hide_entries`.
- The added case covers more than the block under its own filter. Mutating the old code
  showed two more `var` plan behaviours this ticket moves had no test: a computed block,
  and a block cut by a flat filter. The one test pins all three, on dense and sparse `X`,
  passed on the old code, and fails when the fold, the transposition, or the kept
  positions is broken.
- Checks: 834 pass in the query package. A probe of 166 grouped plans, refusals among
  them, returned the same on the old and the new backend across dense, CSR, and CSC `X`,
  both axes, and wide, frame-valued, and `varm` stores.
- Not this ticket: three tests in the handlers' tables module fail before and after,
  because `TablesHandler.query` calls `_table_query`, which is not defined.
