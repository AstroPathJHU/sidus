# 09: The group step is a composition of named steps, built from the plan's reads alone

Status: Done

## Parent

The grouped-lowering-one-path spec, `spec.md` in this feature directory. Its section "The
group step moves to the group evaluator" holds the decisions this ticket refines. The spec
says what the step does and in which order. This ticket says how the step is composed,
which the spec left out.

## What to build

A maintainer reads a grouped plan's execution on the AnnData engine as four statements,
each naming one step, and reads the compiler's grouped lowering as lower, build, validate,
return. Every grouped relation and every refusal is unchanged.

Tickets 02, 06, and 07 moved the group step to the group evaluator, gave it one reduction
path, and numbered its groups with pandas. Each met its criteria. The step they left is
one method that holds every step's body inline:

- The filter and the record grain are applied in the step's body. The grain is applied in
  two places: to the keys before the groups are numbered, and to each operand inside the
  reduction loop.
- The pandas calls that number the groups sit in the step's body, with the rule for a key
  that arrives as a series.
- The reduction loop also names each operand's reduced columns and reshapes them for the
  grouped relation.
- The compiler's grouped lowering finds the block operand, looks up its column names, and
  builds its stored-value predicate. It hands all three to the evaluator as block-specific
  arguments.

After the change the step is the composition below. The sketch comes from the review this
spec was synthesized from and has not been run. It is the shape the maintainer asked for,
written with the names the later tickets settled: the original's `reduce_groups` is the
aggregate evaluator's grouped entry, and the plan's reductions are still passed in.

```python
# the compiler's grouped lowering, once the keys, the operands, and the filter are lowered
evaluator = _GroupEvaluator(expr, keys, reductions, operands, mask, self.axis)
evaluator.validate()
return _AnnDataExpr(fn=evaluator.evaluate, axis=self.axis, query_axis=self.axis)

# the group evaluator: the whole step, top to bottom
def evaluate(self, data):
    keys, members = self._read(data)            # the filter cuts rows or records here, once
    codes, relation = number_groups(keys)
    reduced = [
        _AggEvaluator.evaluate_grouped(m, codes, len(relation), read.operator, self._present)
        for read, m in zip(self.operands, members, strict=True)
    ]
    return finish_groups(self._assemble(relation, reduced), self.plan.groupby, self.reducers)
```

- **Reading.** One helper on the group evaluator returns everything the plan reads, in the
  form the step consumes: the key reads by output label and each operand as its members.
  It is the one place the filter and the record grain are applied. In today's order it
  restricts to the rows a flat filter keeps, runs the key and operand reads, checks the
  ragged structures, cuts the records a ragged filter drops, brings every read to record
  grain under a ragged key, and adapts each operand to its members.
- **Numbering.** A function in the general utilities module numbers the groups. Given the
  key values by output label, it returns each row's group code and the key relation. Its
  contract is today's behaviour:
  - Groups take first-seen order, and only observed categories form a group.
  - A row with any key missing is coded `-1`.
  - The key relation has one row per group in code order, and each key column keeps its
    source dtype and its categories.
  - A key that arrives as a series is grouped by its values, not its index.

  It imports nothing from the query module. It is also what gives another subpackage the
  group codes that the math utilities' grouped reducers take.
- **Reducing.** One call per operand to the aggregate evaluator's grouped entry, with
  nothing else in the loop.
- **Assembling.** One helper on the group evaluator names each operand's reduced columns,
  builds the reduced part of the grouped relation in one construction, and joins it to
  the key relation.
- **Building the evaluator.** The block's column names and its stored-value predicate are
  still built on the compiler, which reads the table and walks the filter. They reach the
  evaluator on the block's compiled read, as the block's storage has since ticket 03. The
  evaluator is then built from the plan, the key reads, the reductions, the operand reads,
  the filter, and the axis. It finds the block operand itself, once, and its validation
  takes no argument.

If the column names or the predicate cannot ride on the compiled read without changing a
refusal's message, the point at which it fires, or the order of two refusals, that one
stays a constructor argument, and a comment on this ticket records which and why. The
composition of the step does not depend on it.

One behaviour this ticket moves has no engine test today, as the review of ticket 07
recorded: a plan that groups on the axis index's name under a flat filter that drops rows.
The index arrives as a series on the kept positions, and the numbering groups it by its
values. Add that engine case first, alone and composed with a second key, with its
expected rows worked from the fixture. Confirm it passes on the current code before
changing any source. A probe on 2026-11-19 ran both plans on the current code and they
returned the rows worked beforehand, so the case is expected to pass. If it does not,
stop and record what it showed in a comment on this ticket.

## Blocked by

- 06: One reduction path replaces the row route and the block route. This ticket reduces
  the loop that ticket left to one call per operand.
- 07: The groups are numbered by pandas. This ticket moves the numbering that ticket
  landed in the step.

Both are Done, so this ticket can start immediately.

## Prior art

The aggregate evaluator's grouped entry, a short method that names what it delegates to.
The math utilities' nesting function, a plain function over arrays that takes what the
step hands it and imports nothing from the query module. The compiled read's storage
flag, a fact about a block operand that rides on its read from the compiler to the
evaluator.

## Seams under test

The AnnData engine's data form and compile, as the spec names it. This ticket adds one
case there.

The numbering function gets no test of its own. The spec decided that a direct test of
the pandas numbering would re-prove pandas, and the engine's composite-key, missing-key,
unseen-category, ragged-key, and index-name cases hold its contract.

## Acceptance criteria

- [x] An engine case pins a plan grouping on the axis index's name under a flat filter
      that drops rows, alone and with a second key, with expected rows worked from the
      fixture, and passes on the current code before any source changes
- [x] The group step is the four statements of the sketch: it holds no conditional, and
      its one loop is one call per operand to the aggregate evaluator's grouped entry
- [x] One helper on the group evaluator returns the key reads and each operand's members,
      and it is the only place the filter and the record grain are applied
- [x] The numbering function sits in the general utilities module, meets the contract
      above, and imports nothing from the query module; the group step holds no pandas
      grouping call
- [x] One helper on the group evaluator assembles the grouped relation, its reduced part
      in one construction, and the wide-block test from ticket 01 stays green
- [x] The evaluator's constructor takes no block position, column names, or stored-value
      predicate, and its validation takes no argument; or the fallback is taken for the
      column names or the predicate and a comment on this ticket records which and why
- [x] The block operand is found once, on the evaluator, and the plan's reductions are
      still listed once
- [x] The compiler's grouped lowering lowers the keys, the operands, and the filter,
      builds the evaluator, has it validate, and returns
- [x] Every refusal keeps its message, the point at which it fires, and its order among
      the others
- [x] No test calls the new helpers or the numbering function directly
- [x] The three grouped test classes on the AnnData engine stay green, unchanged apart
      from the added case, and the query test package stays green
- [x] The docstrings of the group evaluator, its helpers, the numbering function, and the
      compiler's grouped lowering describe what each now does

## Skills

sidus-dataflow-management, codebase-design, sidus-pytest-conventions, sidus-documentation

## Comments

- 2026-11-19: Done. The engine case is a parametrized
  `TestGroupStep.test_index_key_groups_by_name_when_the_filter_drops_rows` (alone and with
  `group`), and it passed before any source changed. The group step is `_read`,
  `number_groups` (in `sidus.utils._utils`), one `_AggEvaluator.evaluate_grouped` call per
  operand, and `_assemble`. The block's column names and stored-value predicate ride on its
  compiled read as `_AnnDataExpr.column_names` and `keeps`, attached in `_block_rows`, so the
  fallback was not taken. The constructor takes the plan, keys, reductions, operands, mask,
  and axis, and `validate()` takes no argument. Both values are now built for every block
  operand, not only the first. A probe compiling seven multi-block plans against the old and
  new source gave identical refusals, so no refusal's message, firing point, or order moved.
  Of the 228 cases in the AnnData engine test module, 89 are in the three `TestGroupStep*`
  classes, and all pass, as does the 831-case query test package.
