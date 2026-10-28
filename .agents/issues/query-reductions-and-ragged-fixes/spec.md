# Query reductions and ragged fixes: numeric reductions, Kleene connectives, typed comparisons

Status: done

## Problem Statement

The query engine reduces a ragged field with `any`, `all`, and `mean` only. An analyst
who wants the number of records a cell carries, or the total of a numeric field across
them, has to pull the ragged array out and reduce it by hand, and that hand-written
reduce has to decide for itself what an empty row is worth. The one numeric reduction the
engine does offer, `mean`, answers an empty or all-missing row with `0.0`, which is a real
value and not a missing one, so it pollutes any average or fraction computed downstream.

Three ragged behaviours are wrong or unguarded:

- A ragged field named with an explicit `obsm` table key fails to resolve, while the same
  field named without a table key resolves. The explicit route tests the whole colon path
  as an `obsm` key where the bare route also tries the path's prefix.
- Comparing a ragged field against a value of the wrong kind escapes as a library
  assertion with no message, or worse, succeeds silently: a string value against a
  numeric field raises a bare `AssertionError`, string membership against a numeric field
  returns the field itself as the mask, and numeric membership against a string field
  raises a numpy `TypeError`. A flat column has the same hole and fails quietly: an
  integer column compared against a string with `eq` or `in` yields an all-`False` mask,
  and with `ne` or `not_in` an all-`True` one, so `where("score", "x", "ne")` keeps every
  row. The ordering operators are not affected, since the node already refuses a value
  that is not a number.
- `or` over two ragged predicates is not three-valued. Awkward's `None | True` is `None`,
  and `None & False` is `None` as well, so a disjunction of two predicates that each
  match on a different element of the same row comes back missing on both elements, and
  `any` over it is `False` for every row.
  ADR 0004 keeps `None` end to end on purpose, and its test of the `and` case passes only
  because the final fill to `False` happens to agree with three-valued logic there; no
  test covers `or`.

## Solution

The reduction vocabulary gains `sum`, `count`, `min`, and `max`. Every numeric reduction
over a ragged field reduces the present values of each row and yields one value per row
with an identity that belongs to the operator: `sum` and `count` over an empty or
all-missing row give `0`; `mean`, `min`, and `max` give `NaN`, which promotes an integer
field to float. `count` counts present values, meaning non-missing ones. Missing values
stay `None` inside awkward right up to the reduction, which is the ADR 0004 rule; the
reduction is the one place where missing becomes a number.

An explicit `obsm` table key resolves a colon path the way the bare path does.

A comparison whose value kind does not match the field kind, a string against a numeric
field or a number against a string field, is refused when the plan is compiled, with a
compile error naming the field, the field's kind, and the value's kind. The rule covers
ragged and flat fields alike and every comparison and membership operator; for a
membership list every value must match the field. On a flat column the refusal replaces
a silently wrong mask, not an error.

`and` and `or` over option-typed ragged masks follow Kleene three-valued logic: a
missing operand defers to the other when the other decides the outcome, so `None | True`
is `True` and `None & False` is `False`, and stays missing otherwise. `not` keeps missing
missing. The reduction's final fill of a missing row to `False` is unchanged. ADR 0004 is
amended to record the connective rule beside the end-to-end rule it already states.

## User Stories

1. As an analyst, I want `agg("airr:umi_count", "sum")` to give me one total per cell over
   that cell's records, so that I do not have to reduce the ragged array myself.
2. As an analyst, I want `agg("airr:locus", "count")` to give me the number of records
   that carry a value, so that cells with no records count `0` and missing entries do not
   count.
3. As an analyst, I want `sum` and `count` over a cell with no records to be `0`, so that
   totals and counts over a population are plain integers I can sum further.
4. As an analyst, I want `mean`, `min`, and `max` over a cell with no records to be
   missing rather than `0`, so that an average or extreme computed over cells does not
   treat an empty cell as a measurement of zero.
5. As an analyst, I want `min` and `max` over ragged fields, so that I can ask for the
   largest UMI count a cell carries without leaving the query language.
6. As an analyst, I want the new reductions over a flat column to collapse it to a scalar
   and over a whole layer to collapse onto the query axis, so that every reduction
   behaves the same way across layouts.
7. As an analyst, I want the new reductions available on a spatial frame column, so that
   the two engines accept the same vocabulary.
8. As an analyst, I want `col("airr:locus", table_key="obsm")` to resolve to the same field
   as `col("airr:locus")`, so that naming the store explicitly is never worse than leaving
   it out.
9. As an analyst, I want `where("airr:clone_id", "0")` against an integer field to fail
   with a message that names the field and tells me the value is a string where the
   field is numeric, so that I can fix the literal rather than read a library traceback.
10. As an analyst, I want `where("airr:clone_id", ["0", "1"], "in")` against an integer
    field to be refused rather than return the field as a mask, so that a typo cannot
    silently select every record.
11. As an analyst, I want `where("airr:locus", [0], "in")` against a string field to be
    refused with the same message, so that both directions of the mismatch are caught.
12. As an analyst, I want the mismatch refused for a flat column too, so that the rule
    is about fields and values, not about layout.
13. As an analyst, I want the mismatch refused when the plan compiles, so that a plan
    compiled once and run over many tables fails before any table is read.
14. As an analyst, I want `or_(where("a:x", 1), where("a:y", 2))` to match a row where the
    first predicate matches on one element and the second on another, so that `any` over
    the disjunction finds the row.
15. As an analyst, I want `and_` over ragged predicates to be `False` on an element where
    either side is `False`, even when the other side is missing, so that a direct ragged
    mask reads the way the reduced one does.
16. As an analyst, I want `not_` over a ragged predicate to keep missing elements missing,
    so that negation does not invent matches.
17. As a developer, I want the reductions' identities to be declared once per operator on
    the engine, so that adding a reduction is adding a row and not a branch.
18. As a developer, I want the connective rule recorded in ADR 0004, so that the next
    reader of the ragged-mask decision sees both halves of it.

## Implementation Decisions

### Vocabulary

- The reduction vocabulary gains `sum`, `count`, `min`, and `max`, constructed from their
  canonical values case-insensitively like the existing members. The `agg` factory's
  docstring and the reduction node's docstring list all seven, and say which yield a mask
  (`any`, `all`) and which yield values (the rest).

### Reductions on the AnnData engine

- Every reduction maps to an awkward reducer for ragged operands and a numpy reducer for
  flat and two-dimensional operands, as today. The return-type rule is unchanged: `any`
  and `all` produce a mask, every other reduction produces computed values; a ragged
  operand keeps its axis, a two-dimensional operand collapses onto the query axis, and a
  flat operand collapses to a scalar.
- A ragged reduction asks awkward for the identity-masked result, so an empty or
  all-missing row is `None` at the boundary, then fills that `None` with the operator's
  identity before converting to numpy: `False` for `any` and `all`, `0` for `sum` and
  `count`, `NaN` for `mean`, `min`, and `max`. The identity is declared per operator in
  one table beside the reducers; the evaluator carries no per-operator branch.
- `count` counts present values. On a ragged operand that is the non-`None` entries of
  each row. On a flat or two-dimensional numeric read it is the non-`NaN` entries along
  the reduced axis; a read with no `NaN` counts its length.
- Filling `NaN` into an integer result promotes it to float. This is documented on the
  `agg` factory. `mean` over an empty row changes from `0.0` to `NaN`; this is the only
  behaviour change to an existing reduction and is documented the same way.
- The result of a ragged numeric reduction is a plain numpy array, never a masked array.
  Masked arrays lose their mask under `np.asarray`, which the pairwise comparison path
  calls, and would expose fill data where a comparison should see a missing value.

### Reductions on the spatial frame engine

- The spatial frame engine's reducer table gains the four reductions as the matching
  pandas column reductions. Frame columns are never ragged, so no identity is involved;
  a reduction over an empty frame yields what pandas yields.

### Table key resolution

- When a table key is given explicitly, the column key is tested against that store first
  as a whole and then, when it carries a colon, by its prefix, which is the order the bare
  route already uses. A column key that resolves by neither raises the existing
  resolution error. The ragged test, a colon in the key and an `obsm` store, is unchanged.

### Typed comparisons

- A comparison or membership predicate with a literal value is checked when the
  comparison compiles, after its column has resolved against the schema table. Column
  resolution and reads live in the engine's store module and evaluation in the engine
  module, so the kind check sits in the comparison's compile step, beside the axis check
  already made there, and asks the resolved read for its dtype. The field's kind is read from the resolved data's
  type: a ragged field from its awkward primitive, a flat column from its numpy or pandas
  dtype. A categorical column takes the kind of its categories. The value's kind is
  string or numeric; a boolean counts as numeric. A membership list is checked value by
  value. A kind that disagrees raises a new compile error case naming the field, the
  field's kind, and the offending value's kind, in the message style of the existing
  compile error cases.
- Only literal values are checked. A value that is itself an expression goes through the
  pairwise path, which already refuses incompatible shapes and is not in scope.
- The check removes the need for the layout-dependent membership branches that today
  route string lists through awkward string membership and numeric lists through numpy;
  those branches stay, but they can rely on the value kind matching the field. The
  numeric branch's regular-layout shortcut through numpy has a missing-value defect of its
  own, fixed by the follow-on spec `query-missing-values-and-mask-contracts`, not here.

### Kleene connectives

- The logical evaluator combines option-typed ragged operands under three-valued logic.
  `and` yields `False` where any operand is `False`, `True` where every operand is
  `True`, and missing otherwise. `or` yields `True` where any operand is `True`, `False`
  where every operand is `False`, and missing otherwise. `not` maps `True` to `False`,
  `False` to `True`, and missing to missing, which is what awkward already does.
- The rule applies whenever a ragged operand carries an option type, and every operand
  takes part. A flat operand never contributes a missing value: it broadcasts across the
  ragged rows as an always-present operand, so a flat `True` decides `or` and a flat
  `False` decides `and` over a missing ragged element. Combinations with no option-typed
  operand, flat or ragged, combine as today.
- The reduction's final fill of a missing row to `False` under `any` and `all` is
  unchanged, so a row that is missing throughout is still never kept.
- ADR 0004 is amended, not replaced: a paragraph records that the connectives are
  Kleene over option types, why (`None | True` must be `True` for a disjunction over two
  ragged paths to be reducible with `any`), and the date.

### Documentation

- The `agg` factory docstring lists the seven reductions, states each identity over an
  empty row, and states the float promotion. The reduction node's docstring names which
  reductions are predicates and which are values. The selecting-data tutorial is not
  touched in this spec.

## Testing Decisions

Behaviour is tested at three seams, exhaustive cases at the owning layer and higher
entry points not pinned, since they add no delta. Inputs come from the ragged table
fixture whose rows are `[1, 2, 3, 0]` elements long with values declared in the fixture
docstring, and from the flat table fixture. Expected values are derived from those
declared values by hand and written into the tests before they run.

- **AnnData engine** (prior art: the engine's reduction, ragged-reduction, logical, and
  where-evaluation test classes), the owning seam:
  - The five numeric reductions over a ragged integer field on an empty row, an
    all-missing row, and a mixed row: the per-row values, the result dtype (integer for
    `sum` and `count`, float for the rest), the computed return type, and the kept axis.
    Pin `mean` over an empty row as `NaN` where the old pin would have been `0.0`.
  - `count` over a ragged field counts non-missing entries only, pinned on a row that
    mixes a value and a `None`.
  - The new reductions over a flat column collapse to a scalar, and over a whole layer
    collapse onto the query axis, as added parameters on the existing cases.
  - `and` and `or` over two ragged predicates whose matches fall on different elements of
    one row: the direct ragged mask value lists, and `any` and `all` over each. Pin the
    `or` case whose rows are all missing today. Pin `and` where one side is `False` and
    the other missing as `False`. Pin `not` keeping missing missing.
  - The type mismatch raises the new compile error at compile time, parametrized over a
    string against a ragged integer field, a number against a ragged string field, a
    string against a flat integer column, and a number against a flat string column, for
    an equality operator and a membership operator; and a matching kind still compiles
    and evaluates. The flat `ne` and `not_in` cases are the ones whose all-`True` mask
    kept every row before, so they are among the parameters.
- **Spatial frame engine** (prior art: its reduction test class), delta only: the four
  reductions over a frame column as added parameters.
- **Table key resolution** (prior art: the table-key test class in the utils tests): a
  colon path with an explicit `obsm` key resolves to `obsm`, and the bare path keeps
  resolving.
- No new pins on the vocabulary enum, which is already parametrized over every member
  set, nor on the public `query` function or the handlers.

## Out of Scope

- Grouped reductions (`groupby`) on either engine.
- Labeling the engine output or naming the reduced column.
- Three-valued logic on the spatial frame engine, whose columns are never option-typed.
- Checking the kind of a value that is itself an expression.
- A per-row `unique` or distinct count.
- The selecting-data tutorial and the Sphinx build.

## Further Notes

- Awkward's identity-masked reductions give `None` for an empty row under every
  operator, so the identity table is the only place the operators differ. Without the
  masked form, awkward's own identities for `min` and `max` are the dtype's sentinel
  extremes, which is why the engine asks for the masked form and fills itself.
- The flat-path type mismatch is included because the same evaluator owns both layouts
  and the rule is about fields and values; numpy answers the flat mismatch with a quiet
  all-`False` or all-`True` mask, so without the guard a typo selects nothing or
  everything with no signal.
- Re-verified against the engine on 2026-10-24, after the backend was split into a
  store module and an engine module: `mean` over an empty row is `0.0`; the explicit
  `obsm` key raises the resolution error; the bare `AssertionError`, the field-as-mask,
  and the numpy `TypeError` all reproduce; `None | True` and `None & False` are both
  missing. The decisions above stand. The `agg` factory now lives in the DSL module and
  is re-exported from `sidus.tools`; the identity table belongs beside the reducers on
  the engine's reduction evaluator.
- The same review found defects outside this spec's three behaviours. They are
  specified in `query-missing-values-and-mask-contracts`, which runs after this set.
- Kleene `and` changes a direct ragged mask only in cells where one side is `False` and
  the other missing, which today read missing and after the fill read `False` either way.
  `any` over such a row is unchanged. `all` is not: awkward's `all` skips a missing
  element, so a row reading `[True, None, None]` reduced to `True` before and reduces to
  `False` under Kleene, which is the correct answer, since those elements fail the
  predicate. (Corrected 2026-10-28 during implementation.)

## Comments

- 2026-10-28, integration review. Two findings were deferred because they exceed this
  spec's stated decisions; they need a decision, not a patch.
  - **Flat operand against an option-typed ragged operand is not Kleene.** The spec says
    a flat operand broadcast across a ragged one combines as today, and ticket 03 keeps
    those pins. Awkward's `True | None` is `None`, so `or_(where("airr:x", 1),
    where("obs_flag", True))` reads missing where the ragged value is missing, and `any`
    drops a cell the flat side alone would keep. The rationale this spec gives for Kleene
    over two ragged paths applies here too. Extending the rule means converting the flat
    broadcast to a non-option awkward operand and applying the connective whenever any
    operand is option-typed; two existing pins would change. 2026-10-28: decided and
    landed this way; a flat operand now takes part in the Kleene combination as a
    never-missing operand, and the two pins were updated to the three-valued reading.
  - **Dense reduction over a fully masked row returns a masked sentinel.** `sum`, `min`,
    `max`, and `mean` over a layer read that an earlier subset masked return a
    `MaskedArray`; a row masked throughout surfaces its fill value (`0`, the dtype
    extreme) under `np.asarray`, which the pairwise comparison path calls. This predates
    the new reductions (`mean` had it) and sits beside the masked-read contract that
    `query-missing-values-and-mask-contracts` decides; the natural fix is filling with
    the same per-operator identity the ragged path uses.
