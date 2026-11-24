# Key labels count in the plan's duplicate-label rule

Type: build
Status: done
Blocked by: None
Skills: sidus-dataflow-management, sidus-pytest-conventions, sidus-exceptions

## What to build

A reduction aliased to a grouping key's label is refused when the plan is built, on
every engine, with the existing duplicate-label message. The plan's shape validation
already refuses a duplicate projection label and a reduction over a key; it now counts
the grouping keys' output labels beside the projections' labels in that check, a key
projected under an alias taking the alias and any other key its field. Today the frame
engine returns an ungrouped column under the key's name for such a plan, and only the
AnnData side of a joined plan catches it.

The engine-side duplicate block label refusal is untouched; it keeps the one case the
engine alone can see, a block column repeating a key or a reduced label.

## Acceptance criteria

- [x] A grouped plan whose reduction is aliased to a key's label is refused at
      construction with the duplicate-label message, whether the key is projected or not
- [x] A key projected under an alias collides on the alias, not on its field
- [x] Every existing plan-shape case in the expression test module stays green
- [x] The new case sits beside the duplicate projection and reduction-over-a-key cases
