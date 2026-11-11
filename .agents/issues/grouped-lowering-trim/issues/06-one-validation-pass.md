# One validation pass raises every operand and filter refusal

Type: build
Status: Done
Blocked by: 05
Skills: sidus-dataflow-management, sidus-pytest-conventions, sidus-exceptions

## What to build

One validator, a sibling of the existing compiled-operand validator and the select
evaluator's mask check, runs once over the AnnData grouped plan's compiled participants
and raises the first rule the plan breaks, in a fixed order: operands, then the mask's
reach, then the block's filter. The operand rules are a block under a ragged key, a
block alias, the mixed axis of a wide store, one block per plan, and a duplicate block
label; the filter rules are the mask's reach and the sparse block filter. The key
refusals fire earlier, in the clause lowering, and are not part of the pass. Every
message is unchanged. A plan breaking two rules may report a different one than today;
the tests pin plans breaking one.

The operand lowering and the block naming become lowering only, their refusals moved
into the pass, and one helper derives a read's display name for every message in place
of the eight derivations spread across the refusal sites.

## Acceptance criteria

- [x] Every grouped operand and filter refusal on the AnnData engine is raised from the
      one validation pass, with its message unchanged
- [x] The key refusals are raised from the clause lowering alone
- [x] A read's display name is derived in one place and every message names a read the
      same way
- [x] The operand lowering and block naming raise nothing
- [x] The three grouped test classes on the AnnData engine stay green unchanged
