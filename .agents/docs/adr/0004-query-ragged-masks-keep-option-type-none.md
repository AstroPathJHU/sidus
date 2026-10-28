# Ragged masks keep option-type `None` end to end (D3)

Predicates over ragged (awkward) fields preserve option types instead of
eagerly filling missing values; resolution happens only at aggregation
(`mask_identity=True` → `fill_none(False)`: missing entries are skipped and
empty rows reduce to False), and a direct ragged mask still carries `None`.
Chosen so information about missingness is not destroyed before the reduction
that decides how to treat it. A bare ragged predicate used as a filter raises
(`CompileIncompatibleFilterError`); users must reduce explicitly with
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

**Amended 2026-10-28: the identity table binds a hidden dense entry too.** A numeric
reduction over a matrix, layer, or wide store read that an earlier subset masked skips
every hidden entry, and a row hidden throughout (or a flat operand hidden throughout)
yields the operator's identity above, so the reducer returns a plain numpy array and a
hidden row reads like an empty ragged row. `count` counts no hidden entry, as it already
did. Chosen over keeping the masked array for its consumers to fill: numpy keeps the mask
through a reduction with `0` or the dtype's fill sentinel under it, `np.asarray` drops the
mask and surfaced that sentinel as a measurement in the pairwise comparison, and the
data form filled to `NaN` only when pandas happened to build the result, so one plan read
`NaN` aliased and a mask bare. A ragged `NaN` and a hidden mask would otherwise mean one
thing in two representations. The read itself stays a masked array (ADR 0002); only its
reduction fills (Ben, 2026-10-28).

**Amended 2026-10-28: a ragged selection skips a missing element too.** The selection is
the second boundary, beside the reduction, where a missing ragged element is resolved: a
ragged mask consumed as a selection fills missing to `False`, so the data form of
`select(col("airr:umi"), where=where("airr:umi", 5))` keeps only the elements whose
predicate is `True`, the same elements the subset-table form keeps. The direct mask the
mask form returns still carries `None`; only its consumption as a selection fills. Chosen
because the data form indexed the field with the option-typed mask and returned `None`
in place of every missing element, so a selection filtered by value reported elements
that never matched, and the two selecting forms of one plan disagreed (Ben, 2026-10-28).
