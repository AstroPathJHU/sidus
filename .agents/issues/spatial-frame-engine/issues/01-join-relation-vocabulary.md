# Join relation vocabulary

Type: grilling
Status: resolved

## Question

What fills the four-field `Join`'s relation and key slots in the IR, replacing the
landed key-Column shape?

- Which node types are valid as `left`/`right`: `Select` as a relation; the `SQL`
  node's shape and the schema/grain metadata surface the inference seam reads (output
  fields, `instance_key`) — descriptive-only this effort, but the slot types must
  admit it; and how the *resolved spatial relation* is represented — a serializable
  reference node (element id) or an out-of-band pairing held by the coordinator. At
  stake: whether a resolved plan still round-trips through `model_dump()`, the module
  contract stated at the top of `src/sidus/tools/query/_expr.py`.
- `left_on`/`right_on` types: plain field names, or `str | tuple[str, str]` to keep
  the compound-key case `Column.instance_key` supports today.
- Where relation-identity metadata (`table_name`, `region_key`) lives once the Join no
  longer owns any SpatialData metadata (spec invariant), and what replaces
  `Join.is_bound` (currently keyed on `right.table_name`).
- What the migration does to `Select.join`, `dsl.join()`, and `Query.with_join`
  signatures — `how=` grammar sugar survives; the resolved form replaces it.

## Answer

Resolved 2026-08-25 (grilling rounds 1–4).

### Node shape

`Join` stays a serializable pydantic `Expr` (round-trips per the `_expr.py` module
contract) and becomes five-field:

```python
Join(
    left: Projection | None,                 # Column | Agg | Alias
    left_on: str | tuple[str, str] | None,
    right: Projection | None,
    right_on: str | tuple[str, str] | None,
    how: JoinType = JoinType.INNER,
)
```

No relation nodes enter the IR: no element-reference node, no `Select`-valued slots,
no SQL node (no SQL implementations this effort — the string `_on` keys are the
SQL-compatibility surface). The spatial side is contextual: the query attaches to a
spatial frame via the elements spine (`tools.elements`; requests address elements,
spatial and tables alike, never data inside them), so a Join never names an element.

### Roles (model C, invariant-linked)

- `left_on`/`right_on` — the explicit binding: what the two sides join by.
- `left`/`right` — how each side is evaluated, including the table reference: the
  resolver fills the right expression's underlying `Column.table_name`;
  `region_key`/`instance_key` also live on the Columns. The Join's own fields carry
  no SpatialData metadata.
- A join-side `Column` is an ordinary `Projection` and doubles as the plan's
  row-producing projection only when no other projection is provided.
- `Column.instance_key` stays intrinsic grain metadata (seed-spec final invariant);
  it is the derivation source for missing keys, never overwritten.

### Implicit join and convergence

Implicit joins are durable, first-class, and have three spellings, all completed by
the resolver at the elements-spine level: (1) no join clause at all — two independent
projections over different relations; (2) policy-only `Join(how=...)`; (3) a partial
`Join`. Explicit means the user supplied the binding. Convergence rule: the resolver
derives missing keys from `instance_key` (verifying it is not `None`, and consistency
when both exist) and **writes them into `left_on`/`right_on`** — every resolved Join
carries all four slots plus `how`, so downstream coordinators/engines read one place
and need no implicit/explicit branching.

### Keys and validation

- `_on` typing: `str | tuple[str, str]`, preserving the compound-key merged-table
  case (`MultiIndex` via tuple `instance_key`). Arity must match across sides.
- Node-level `model_validator`s check internal consistency only when parts are
  present, never requiring presence (implicit joins arrive partial): `_on` arity
  match; a bare `Column`'s `column_key` and an `Alias` label must agree with their
  side's `_on`; an `Agg` side's `_on` is accepted as declared (grouping context
  lives on `Select`).
- The resolver owns key derivation, completeness, and uniqueness (ticket 05 places
  the seam); grain enforcement remains ticket 06.

### Naming and migration

- `is_bound` → `is_resolved`: all four slots present and the annotation side pinned
  (the right expression's underlying `Column.table_name` set, reaching through
  `Alias`/`Agg`). No production consumers existed, so only tests/doctests move.
- `dsl.join()` re-signatures to
  `join(left=None, left_on=None, right=None, right_on=None, how="inner")` (seed-spec
  order); `Select.join`, `Query.with_join`, and the parser's `how=` normalization
  keep their shapes. No deprecation shim (pre-release node).
- External modules gain `join=`/`how=` kwargs after this effort (map Out of scope).

Map corrections made during this ticket: seed-spec path fixed; the Notes'
"policy-only joins survive only as user grammar the resolver replaces" wording
overturned; Out of scope gained the external-kwargs follow-up. Glossary updated:
**Elements spine** added; **Join** and **Implicit join** sharpened.

## Comments

Grilling round 1 (2026-08-25) settled:

- `left`/`right` stay column-naming expressions; **no relation nodes** enter the IR.
  The spatial side is contextual — the query attaches to a spatial frame on the
  elements spine; the Join never names a spatial element. The resolver pins the
  annotation side by filling `right.table_name`.
- The node gains `left_on`/`right_on` and remains a serializable pydantic `Expr`
  (round-trips per the `_expr.py` module contract). Exposing string keys is the
  SQL-compatibility surface; no SQL node or implementation in this work.
- `left_on`/`right_on`: `str | tuple[str, str]` (compound key preserved for the
  merged-table MultiIndex case), required once resolved, arity-match validated.
- Policy-only `Join(how=...)` is the durable implicit-join spelling (map Notes
  corrected). External modules gain `join=`/`how=` kwargs post-effort (map Out of
  scope updated).

Open for round 2: exact relationship between the Column slots and the `_on` keys;
slot typing (`Expr` vs `Projection`); resolved-ness predicate replacing `is_bound`.
