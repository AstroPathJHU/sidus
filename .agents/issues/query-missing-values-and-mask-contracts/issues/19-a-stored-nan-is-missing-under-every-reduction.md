# A stored `NaN` is missing under every reduction

Type: build
Status: done
Blocked by: None
Skills: sidus-dataflow-management, sidus-pytest-conventions, sidus-uv-commands

## What to build

An analyst reduces a float read that holds a `NaN`, `agg("X", "mean")` over a matrix
where one feature was not measured on one cell, and the `NaN` is skipped the way a
hidden entry of a masked read and a ragged `None` already are: `sum`, `mean`, `min`, and
`max` reduce the present values, and a row of nothing but `NaN` takes the operator's
identity the reducers already declare, `0` for `sum` and `NaN` for `mean`, `min`, and
`max`. This is the answer numpy's `nan*` family and pandas' default skip give, and it
holds on every carrier: a spanning matrix or layer reduced onto the query axis, a wide
store reduced onto its axis, a flat column reduced to a scalar, a ragged field reduced
along its rows, and a spatial frame column. Decided by ticket 17 on 2026-10-28; a `NaN`,
a ragged `None`, and a hidden masked entry are one thing in three representations.

One rule at the operand, not per operator: the `NaN` is made missing through the
backend's one missing predicate before any reducer runs, so the dense reducer's existing
skip-and-fill and the ragged reducer's existing `None` handling do the rest, and `any`
and `all` follow for free with no text of their own. The reducer carries no
per-operator branch and the identity stays declared once per operator.

`count` excludes a `NaN` everywhere. The dense `count` already does and is pinned; the
ragged `count`, which counts a `NaN` today, changes, so the dense and ragged `count`
agree about whether a `NaN` is present. The spatial frame engine already skips a `NaN`
through pandas; its behaviour is pinned as the rule, not changed, so the two engines
answer the same flat reduction the same way. An integer read carries no `NaN` and is
untouched. The ticket changes no ADR, glossary entry, or spec text; ticket 17's answer
is the record.

## Acceptance criteria

- [x] On a float layer with one row holding a `NaN` among present values and one row of
      nothing but `NaN`, `mean`, `min`, and `max` over the layer are pinned as a plain
      float array that reduces the present values on the first row and holds `NaN` on
      the second, `sum` with the present values' sum and `0`, and `count` with the
      present count and `0`.
- [x] A comparison against the reduction, including `ne`, is pinned to leave the
      all-`NaN` row unmatched.
- [x] A flat float column holding a `NaN` reduced with `mean` is pinned to the mean of
      its present values; a wide store with a `NaN` row is pinned to the per-row
      identity on that row and the present values' reduction elsewhere.
- [x] A ragged float field holding a `NaN` element is pinned to reduce its present
      elements under `mean` and `sum`, and `count` excludes the `NaN`; a row of nothing
      but `NaN` takes the identity.
- [x] On the spatial frame engine, `mean` over a column holding a `NaN` is pinned to the
      mean of the present values and `count` to the present count, the same answer the
      AnnData engine gives for the same column.
- [x] The `NaN` is made missing at the operand through the backend's missing predicate;
      the reducer carries no per-operator branch, the identity stays declared once per
      operator, and the masked-read and ragged identity pins pass unchanged.
- [x] `uv run ruff check` and `uv run ruff format --check` pass on the changed files, and
      the AnnData and spatial frame backend test modules pass.
