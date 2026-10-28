# Ragged masks keep option-type `None` end to end (D3)

Predicates over ragged (awkward) fields preserve option types instead of
eagerly filling missing values; resolution happens only at aggregation
(`mask_identity=True` → `fill_none(False)`: missing entries are skipped and
empty rows reduce to False), and a direct ragged mask still carries `None`.
Chosen so information about missingness is not destroyed before the reduction
that decides how to treat it. A bare ragged predicate used as a filter raises
(`CompileError.RAGGED_FILTER`); users must reduce explicitly with
`agg="any"/"all"` (Ben, 2026-08-18).

**Amended 2026-10-28: connectives are Kleene over option types.** When an operand of
`and` or `or` is an option-typed ragged mask, the ragged operands combine under
three-valued logic: `and` is `False` where any operand is `False`, `or` is `True` where
any operand is `True`, each is decided where every operand is present, and the result is
missing otherwise; `not` keeps missing missing. Corrected 2026-10-28 after integration
review: every operand takes part, and a flat operand, which never carries a missing
value, broadcasts across the ragged rows as an always-present operand, so `None | True`
is `True` and `None & False` is `False` whichever side is flat. Awkward's own
connectives propagate `None` (`None | True` is `None`), so a disjunction over two ragged
paths whose matches
fall on different elements of a row came back missing on exactly the elements that
matched, and `any` could never keep the row. `None | True` must be `True` for such a
disjunction to be reducible with `any`. Also corrected 2026-10-28: the `fill_none(False)`
above holds only for `any` and `all`. Each reduction fills missing entries with its own
identity, so a row with no present values reduces to `False` for `any` and `all`, `0` for
`sum` and `count`, and `NaN` for `mean`, `min`, and `max`.
