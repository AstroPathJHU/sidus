# What does a missing flat value do under `ne`, `not_in`, and `not`?

Type: grilling
Status: resolved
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

## Comments

### Grilling round 1 (2026-10-28)

Settled:

- **Rule**: three-valued. A missing flat value satisfies no comparison, positive or
  negative, and `not` of missing is missing, so `ne`, `not_in`, and `not(eq)` all drop
  the row. Rejected: pandas-as-it-stands made uniform (reads "not equal" as "not known to
  be equal"); declaring the per-dtype table (leaves the engines disagreeing).
- **Coverage**: one rule for every comparison operator. The `>`-family, `between`, and
  `in` already drop a missing value on every dtype in both engines and are declared and
  pinned, not changed; `ne` and `not_in` change on the dtypes where they keep today.
  Bitwise operators are covered by the statement, since their nullable result is `<NA>`.
- **Engines**: the rule binds both engines, and the frame engine changes in the same
  build. A probe on 2026-10-28 showed the frame engine already drops under `not(eq)` on
  nullable dtypes (pandas keeps `<NA>` through `~` and boolean indexing drops it) while
  the AnnData engine keeps (it fills `<NA>` to `False` at the comparison and `~` then
  resurrects the row); the two engines match on every other cell of the table.
- **Cost named**: a categorical `ne` today keeps cells whose value is missing, and after
  the change no comparison spelling selects a missing row. Whether a spelling is added is
  a round-2 question.

### Grilling round 2 (2026-10-28)

Settled:

- **Carrier**: a flat comparison yields a nullable boolean mask, missing where its value
  is missing or where the read was masked; connectives combine under Kleene logic;
  every boundary fills to `False` (the filter, the mask form's output). Rejected:
  compile-time negation push-down (no single complement for `between` and bitwise, and
  blind to `not` over a masked read). The spec's decided items "every flat predicate is
  a numpy mask" and "a masked-read comparison returns a plain boolean array" are
  amended in wording, not re-decided: both hold at the boundary.
- **Missing-row spelling**: out of scope for this effort, recorded on the map.
- **Record**: a new ADR, not an amendment to ADR 0004; glossary gains **Missing**.
- **Decided boundaries unchanged**: the no-op keeps every row; a reduction fills at the
  reduction, so `not` over a reduction inverts a known boolean.

## Answer

The engines follow three-valued logic over missing values, recorded as
[ADR 0011](../../../docs/adr/0011-query-predicates-are-three-valued-over-missing-values.md)
and the glossary term **Missing**.

- A missing flat value satisfies no comparison, positive or negative, and `not` of
  missing is missing. `ne`, `not_in`, and `not(eq)` all drop the row, on every dtype.
- One rule for every operator. The `>`-family, `between`, and `in` already drop a
  missing value on every dtype in both engines and are pinned, not changed; `ne` and
  `not_in` change where they keep today; the bitwise operators are covered by the
  statement.
- The rule binds both engines, and the frame engine changes in the same build. The frame
  engine today drops under `not(eq)` on nullable dtypes while the AnnData engine keeps;
  every other cell of the table matches.
- A flat comparison carries missingness as a nullable boolean mask, missing at a missing
  value and at a hidden entry of a masked read; connectives are Kleene; the filter and
  the mask form's output fill missing to `False`. The spec's decided items on the
  flat-predicate representation and the masked-read comparison are reworded to say so.
- Unchanged: the no-op predicate keeps every row, and a reduction fills missing to
  `False` at the reduction, so `not` over a reduction inverts a known boolean.
- No comparison selects a missing row; an explicit `is_missing` spelling is out of
  scope for this effort.
