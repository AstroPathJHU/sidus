# The grouped participants ride on the artifacts the engines already have

Type: build
Status: Done
Blocked by: None (can start immediately)
Skills: sidus-dataflow-management, sidus-pytest-conventions, codebase-design

## What to build

The grouped lowering carries its state on the types the query module already has, and
the four records it added for itself go: `GroupKeys` with its two engine subclasses,
`_CompiledReduction`, `_Block`, and `_Participants`. Each is read by one module and
validates nothing, so under the type rule in `sidus-dataflow-management` none earns a
type of its own. Every grouped relation is unchanged.

The grouping clause lowers to the engine's own compiled artifact. The shared piece in the
group-step module is one function that compiles each key by the engine's key compiler and
returns the reads by key column; each engine's `compile_groupby` wraps those reads in its
own artifact, the one its other lowerings return, so the compiler contract test's visitor
still descends into the clause and no artifact subclass exists for the keys.

A reduction's operand read carries the reduction on the compiled artifact itself: the
operator as a field of the shared compiled artifact, beside the return type it already
records, and the reduction's output label as the artifact's label. The operands are then a
tuple of the engine's artifacts, and the frame engine's pairing of label and operator
reads from the same fields.

The participants and the block are the group evaluator's own state. The evaluator is
built once per grouped plan from the key reads, the operand reads, and the mask; it holds
the block's position, column names, and hiding rule as attributes; the validation pass
and the derived reducers mapping become its methods, in place of the validator class and
the participants record. The row route, the block route, and the sparse reducer keep
their behaviour.

## Prior art

The ungrouped select lowering, where `compile_clauses` hands the compiled columns and
the mask on as a plain tuple and one artifact, and the compiled artifact's own `label`,
`field`, and `return_type` fields, which already carry a read's output identity.

## Acceptance criteria

- [x] `GroupKeys`, `_GroupKeys`, `_SpatialFrameKeys`, `_CompiledReduction`, `_Block`,
      and `_Participants` are gone; the group-step module defines functions and no class
- [x] `compile_groupby` on each engine returns that engine's compiled artifact, and the
      compiler contract test's visitor and depth-first expectation hold unchanged
- [x] A grouped operand's compiled artifact carries its operator and its output label
- [x] The three grouped test classes on the AnnData engine and the frame engine's grouped
      class stay green unchanged
- [x] Every grouped relation's rows, columns, order, dtypes, and identities are unchanged

## Comments

- 2026-11-12: The AnnData grouped lowering builds its evaluator from `compile_keys` directly
  rather than through `compile_groupby`, because the evaluator judges each key's read (its
  shape for the record grain, the block rule, and the filter's reach) and the clause's
  artifact carries only the joined read. `compile_groupby` wraps the same function, so the
  dispatch stays honest over every node kind; the frame engine's grouped lowering still
  reads its keys through `compile_groupby`, since it needs only the joined read. The
  operator field is set on a grouped operand's read only; `compile_agg` leaves it unset.
- 2026-11-12 (supersedes the comment above): The clause's artifact now carries each key's
  compiled read in a `reads` field on the shared compiled artifact. The AnnData evaluator
  holds the artifact `self.compile(expr.groupby)` returns: its group step calls it for the
  key values, as the frame engine's does, and its validation judges the keys by `reads`.
  `compile_keys` is called only from each engine's `compile_groupby`. A field on the
  existing artifact, not a keys subclass, follows the type rule this ticket cites.
