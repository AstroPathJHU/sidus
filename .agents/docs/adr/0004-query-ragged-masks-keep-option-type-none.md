# Ragged masks keep option-type `None` end to end (D3)

Predicates over ragged (awkward) fields preserve option types instead of
eagerly filling missing values; resolution happens only at aggregation
(`mask_identity=True` → `fill_none(False)`: missing entries are skipped and
empty rows reduce to False), and a direct ragged mask still carries `None`.
Chosen so information about missingness is not destroyed before the reduction
that decides how to treat it. A bare ragged predicate used as a filter raises
(`CompileError.RAGGED_FILTER`); users must reduce explicitly with
`agg="any"/"all"` (Ben, 2026-08-18).
