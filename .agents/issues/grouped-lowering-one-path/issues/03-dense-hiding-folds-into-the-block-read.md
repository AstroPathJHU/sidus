# 03: A dense block's hidden entries are masked where the block is read

**Status:** ready-for-agent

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

- [ ] An engine case pins a `var` plan grouping a dense spanning block under a filter on
      the block's own values, with expected values worked from the fixture, and passes on
      the current code before any source changes
- [ ] Under a block filter, a dense block operand's compiled read returns the block masked
      where the filter does not keep an entry
- [ ] The group step has no branch that hides a dense block's entries, and the table is
      not passed to the reduction
- [ ] The hiding attribute is called one way, with stored values, and is unset for every
      plan but a sparse block under a filter on its own values
- [ ] A spanning block on a `var` plan is oriented in one place
- [ ] The refusal of a sparse block filtered through another store keeps its message and
      fires at compile, for a bare and an aliased operand
- [ ] The three grouped test classes on the AnnData engine stay green, unchanged apart
      from the added case
- [ ] The docstrings that describe the hiding rule state its one contract

## Skills

sidus-dataflow-management, sidus-pytest-conventions, sidus-documentation
