# What does a missing flat value do under `ne`, `not_in`, and `not`?

Type: grilling
Status: open
Blocked by: None

## Question

On a flat column, the three spellings of "not equal" disagree about a missing value, and
the answer also depends on the dtype. Observed on the AnnData engine on 2026-10-24, with
the missing row marked:

| column dtype | `eq` | `ne` | `not_in` | `not(eq)` |
|---|---|---|---|---|
| nullable integer, nullable string | drop | drop | keep | keep |
| categorical | drop | keep | keep | keep |
| float with `NaN` | drop | keep | keep | keep |

Which rule should the engines follow, and does it bind the spatial frame engine too?

- Three-valued: a missing value satisfies no comparison, positive or negative, and `not`
  of missing is missing, so every spelling drops the row. This matches SQL and the
  ragged rule ADR 0004 states, where a missing element is skipped at the boundary.
- Pandas as it stands, made uniform: `ne` and `not_in` keep a missing row on every dtype,
  and `not` inverts whatever `eq` gave.
- Declare the present per-dtype table and document it.

Points to settle in the answer: whether `>`-family comparisons on a missing value are
in the same rule (today they drop the row on every dtype); whether the rule is a new ADR
or an amendment to ADR 0004; and whether the spatial frame engine, which runs pandas
over frame columns, changes in the same build or is pinned for its delta later.
