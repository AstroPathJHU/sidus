# 02: The group step runs on the group evaluator

**Status:** ready-for-agent

## Parent

The grouped-lowering-one-path spec, `spec.md` in this feature directory. Its section "The
group step moves to the group evaluator" holds the decisions this ticket implements.

## What to build

A grouped plan's execution reads top to bottom in one method on the group evaluator, and
the AnnData compiler's grouped lowering holds no run-time logic. Every grouped relation
and every refusal is unchanged.

Today the compiler's grouped lowering builds the group step as a closure and calls back
into the group evaluator several times. For every other node the compiler lowers the node
to a read and an evaluator gives the read its run-time meaning.

After the change the compiler's grouped lowering builds the evaluator from the key reads,
the operand reads, and the compiled filter, has it validate, and returns an artifact whose
executable is the evaluator's step. The step is one method. In order, it restricts to the
rows a flat filter keeps, reads the keys and the operands, checks the ragged structures,
cuts the records a ragged filter drops, brings the reads to record grain under a ragged
key, numbers the groups, reduces each operand, assembles the grouped relation, and
finishes it.

The facts the step derives from the plan are set when the evaluator is built: each key's
output label, the key that sets the record grain, whether the filter drops rows or cuts
records, and each reduced column's operator. The block's position is found once and the
plan's reductions are listed once. One helper returns an operand's output column names,
its label or the block's names, and the reducers mapping, the block acceptance, and the
assembly all read it.

The group evaluator stays the one evaluator with state, built once per grouped plan. The
grouping clause still lowers under `compile_groupby`, and the key refusals stay where they
are. This ticket moves code and removes repeated derivations; it changes no reduction.

## Blocked by

- 01: A wide grouped relation is assembled in one construction. The helper for an
  operand's output column names is read by the assembly that ticket builds.

## Prior art

The aggregate and logical evaluators, whose `evaluate` holds the run-time meaning while
the compiler's method for the node returns an artifact that calls it. The frame engine's
grouped lowering has the same outline of keys, operands, filter, group step, and finish.

## Acceptance criteria

- [ ] The compiler's grouped lowering builds the evaluator, has it validate, and returns;
      it defines no closure that runs the group step
- [ ] The group step is one method on the group evaluator that performs the steps above in
      that order
- [ ] Each key's output label, the grain key, the filter's two flags, and the reducers
      mapping are set when the evaluator is built
- [ ] The block's position is found once and the plan's reductions are listed once
- [ ] One helper returns an operand's output column names, and the reducers mapping, the
      block acceptance, and the assembly read it
- [ ] The grouping clause lowers under `compile_groupby`, and every refusal keeps its
      message and fires where it fires today
- [ ] The three grouped test classes on the AnnData engine stay green unchanged
- [ ] The docstrings of the group evaluator and of the compiler's grouped lowering
      describe what each now does

## Skills

sidus-dataflow-management, codebase-design, sidus-documentation
