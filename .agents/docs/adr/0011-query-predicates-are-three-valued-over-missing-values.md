# Query predicates are three-valued over missing values

A missing value satisfies no comparison, positive or negative: `eq`, `ne`, the
`>`-family, `between`, `in`, `not_in`, and the bitwise operators all leave a missing
value unmatched, and `not` of missing is missing, so no spelling of "not equal" keeps a
row whose value is missing. The rule binds both query engines and every flat dtype
(nullable integer and string, categorical, float `NaN`), and it binds a comparison over a
read an earlier subset masked, whose hidden entries are missing. To keep `not` exact, a
flat comparison yields a nullable boolean mask, missing where its value is missing;
connectives combine it under Kleene logic as ADR 0004's ragged amendment does, and every
boundary that consumes a mask (the filter, the mask form's public output) fills missing
to `False`. Two boundaries decide missingness before `not` can see it and are unchanged:
the no-op predicate (`None` or `"any"`) is an all-`True` mask that filters nothing, and a
reduction over a ragged mask fills missing to `False` at the reduction (ADR 0004), so
`not` over a reduction inverts a known boolean.

Chosen because it is the one rule under which the three spellings agree with each other
and with the two boundaries that already followed it: a missing ragged element is skipped
at the reduction (ADR 0004) and a hidden entry of a masked read never matches (ADR 0002,
this spec). Before it, the AnnData engine filled a nullable comparison to `False` and
then let `~` resurrect the row, categorical and float `ne` kept missing rows because
`NaN != x` is `True`, and the frame engine, which keeps pandas `<NA>` through `~`,
disagreed with the AnnData engine on `not(eq)` for nullable dtypes. Rejected: pandas
semantics made uniform across dtypes (`ne` keeps missing), which reads "not equal" as
"not known to be equal"; declaring the per-dtype table, which leaves the engines
disagreeing; pushing negation into the comparison at compile instead of carrying
missingness, which has no single complement for `between` or the bitwise operators and
does nothing for `not` over a masked read. Consequence: no comparison selects a missing
row, and an explicit `is_missing` spelling is a separate effort (Ben, 2026-10-28).

**Amended 2026-11-04: a missing value names no group.** Grouping by a key is an
equality test per group, so the rule above binds a grouping key as it binds a
predicate: a row whose key is missing (nullable `NA`, float `NaN`, a category with no
code, a ragged `None` at record grain) drops before grouping, a composite key with one
missing component drops as a whole, and there is no opt-in for a missing group, since
that is the `is_missing` spelling this ADR already names as a separate effort. The rule
binds both query engines and every key dtype, enforced by rule rather than by each
library's `dropna` default, which pandas and dask share today and awkward does not
offer. It matches the coordinator, which already drops a null binding before a join
because a null names no instance (Ben, 2026-11-04).
