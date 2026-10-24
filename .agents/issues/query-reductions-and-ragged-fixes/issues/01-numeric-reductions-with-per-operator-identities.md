# Numeric reductions with per-operator identities on both engines

Type: build
Status: ready-for-agent
Blocked by: None
Skills: sidus-dataflow-management, sidus-pytest-conventions, sidus-documentation, sidus-uv-commands

## What to build

An analyst writes `agg("airr:umi_count", "sum")`, `agg("airr:locus", "count")`,
`agg("airr:umi_count", "min")`, or `agg("airr:umi_count", "max")` and gets one value per
cell over that cell's records, the way `mean` already works. The reduction vocabulary
accepts the four new members case-insensitively beside `any`, `all`, and `mean`. On the
AnnData engine a ragged reduction reduces the present values of each row and fills an
empty or all-missing row with the operator's own identity: `0` for `sum` and `count`,
`NaN` for `mean`, `min`, and `max`, and `False` for `any` and `all`, declared once per
operator in a table beside the reducers rather than branched in the evaluator. `count`
counts present values: non-`None` entries of a ragged row, non-`NaN` entries of a flat or
two-dimensional numeric read. Filling `NaN` promotes an integer field to float, and
`mean` over an empty row becomes `NaN` where it was `0.0`; both are documented on the
`agg` factory, whose docstring lists all seven reductions and their identities, and the
reduction node's docstring names which reductions are predicates and which are values.
The result of a ragged numeric reduction is a plain numpy array, never a masked array.
Over a flat column the new reductions collapse to a scalar and over a whole layer onto
the query axis, with the computed return type, as `mean` does. The spatial frame engine's
reducer table gains the same four as the matching pandas column reductions, so both
engines accept the whole vocabulary.

## Acceptance criteria

- [ ] `AggregateOperator` carries `sum`, `count`, `min`, and `max`; `Agg(operator="sum")`
      validates; the `agg` factory docstring lists the seven reductions, each identity
      over an empty row, and the float promotion; the reduction node's docstring names
      the predicate reductions and the value reductions.
- [ ] On the AnnData engine the five numeric reductions over a ragged integer field are
      pinned on an empty row, an all-missing row, and a mixed row for their values, their
      dtype (integer for `sum` and `count`, float for `mean`, `min`, `max`), the computed
      return type, and the kept axis; `mean` over an empty row is pinned as `NaN`;
      `count` is pinned to skip a `None` entry on a mixed row.
- [ ] The new reductions over a flat column collapse to a scalar and over a whole layer
      collapse onto the query axis, as added parameters on the existing reduction cases.
- [ ] The identity is declared per operator in one table beside the reducers; the
      evaluator carries no per-operator branch; the ragged result is a plain numpy
      array.
- [ ] The spatial frame engine accepts the four reductions over a frame column, pinned as
      added parameters on its existing reduction case.
- [ ] `uv run ruff check` and `uv run ruff format --check` pass on the changed files, and
      the AnnData and spatial-frame backend test modules pass.
