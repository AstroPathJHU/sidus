# The joined table side reads as an ungrouped projection

Type: build
Status: done
Blocked by: 01, 02
Skills: sidus-dataflow-management, sidus-pytest-conventions, domain-modeling, sidus-documentation

## What to build

For a grouped joined plan the coordinator's annotation relation is the ungrouped
projection of the binding key columns, then each table-side key aliased to its output
label, then each table-side reduction's operand aliased to the reduction's output label,
filtered by the table-side conjuncts and restricted by sample and region as every
annotation sub-plan is, read through the engine's ordinary data form. Everything after
the read is unchanged: null bindings dropped, the grain rule checked, integer and
boolean labels made nullable under a left join, the merge, and the post-merge rebuild of
the plan over the annotated frame.

The participants capability on the engine protocol, the engine method that reads
participants, the compiler method that lowers them, the flag that compiles the table
side of a joined plan, the helper that refuses a non-flat read across the join, and the
joined non-flat message are deleted. The coordinator's table engine is typed by the base
engine protocol again, and the protocol module's docstring no longer names the deleted
capability.

The refusals the participants path ran are covered elsewhere: a floating-point key and
a foreign listed category by the frame engine's group step after the merge, an
opposite-axis metadata key by the existing lookup refusal, a block or ragged key or
operand by the projection rule, and a reduction aliased to a key's label by the plan's
shape validation. The implementer appends one dated comment to ADR 0013 recording that
the table-side non-flat refusal is now the AnnData projection rule, covering keys and
operands alike, and that the remedy it names is the general one. The decision itself is
not rewritten.

## Acceptance criteria

- [x] Every coordinator test over joined grouped plans stays green unchanged, except
      the two below
- [x] The test that reads participants through the deleted engine method is deleted
- [x] The test that refuses a spanning table-side participant keeps its seam and matches
      the projection rule's message fragment
- [x] No module imports or names the participants capability, its engine method, its
      compile path, the joined flag, the across-join helper, or the joined non-flat
      message
- [x] The coordinator's table engine is typed by the base engine protocol
- [x] ADR 0013 carries one dated amendment comment and its decision text is unchanged
- [x] The handlers' query tests stay green
