# 12: Five-field `Join` node and `is_resolved`

**What to build:** A plan can carry an explicit binding. A user or the resolver writes
`left_on`/`right_on` beside the evaluation slots `left`/`right` and the `how` policy, a
partial join constructs cleanly, a resolved join reports itself through `is_resolved`,
and the whole node round-trips through serialization. This is the prefactor the
resolver, the coordinator, and the engines read from; no consumer changes land here.
Spec: Implementation Decisions → Join IR; Testing Decisions seam 1.

**Blocked by:** None (can start immediately).

**Skills:** sidus-dataflow-management, sidus-pytest-conventions, sidus-documentation

**Status:** done

- [x] `Join` carries `left`, `left_on`, `right`, `right_on`, `how`; the `_on` slots are
      typed `str | tuple[str, str] | None`; `model_dump()` / `model_validate()` preserves
      all five with the concrete node types intact.
- [x] Validators check consistency only when parts are present: `_on` arity matches
      across sides; a bare `Column`'s `column_key` or an `Alias` label agrees with its
      side's `_on`; an `Agg` side's `_on` is accepted as declared; every implicit spelling
      (no clause, policy-only, partial) constructs without error.
- [x] `is_bound` is renamed `is_resolved`: all four slots present and the right side's
      underlying `Column.table_name` set, reaching through `Alias` and `Agg`. No shim; the
      tests and doctests that used `is_bound` move.
- [x] `dsl.join` takes `(left=None, left_on=None, right=None, right_on=None, how="inner")`;
      `Select.join`, `Query.with_join`, and the parser's `how=` normalization keep their
      shapes and tests.
- [x] `Column.instance_key` is documented as the user's grain assertion; the
      `Column.region_key` docstring no longer claims the resolver sets it.
- [x] Tests land at the IR seam (the expression, DSL, and query test modules): construction,
      validators, `is_resolved`, round-trip; expected values are literals, not recomputed.
- [x] The query package docstring names the new fields; ruff check and format pass on
      changed files; the targeted pytest nodes pass with warnings as errors.

## Comments

Implemented 2026-10-14 (commit 57da67e). Two readings the spec left implicit, now
recorded in the spec's Join IR section:

- Agreement against a compound `_on` is membership: a bare `Column`'s `column_key` or an
  `Alias` label must be one of the pair. Strict equality would make every compound binding
  unconstructible with a `Column` side.
- `left`/`right` are typed with the discriminated `Projection` union, so `Join` defaults a
  kind-less mapping side to `kind: "column"` in a `before` validator, mirroring
  `ValueExpression.as_projection`; the parser's raw join grammar is unchanged.

`QueryCONST.LEFT`/`RIGHT` were added for the slot names (`DCONST.LEFT_JOIN`/`RIGHT_JOIN`
name pandas policies, not slots). Code review (standards + spec axes) ran against
`61157d1`; review fixes landed in the follow-up commit.
