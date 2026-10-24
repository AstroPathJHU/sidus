# Kleene connectives over option-typed ragged masks, recorded in ADR 0004

Type: build
Status: ready-for-agent
Blocked by: None
Skills: sidus-dataflow-management, sidus-pytest-conventions, sidus-documentation, domain-modeling, sidus-uv-commands

## What to build

An analyst writes `or_(where("a:x", 1), where("a:y", 2))` over two ragged paths whose
matches fall on different elements of one row, and `any` over it finds the row. The
logical evaluator combines option-typed ragged operands under three-valued logic: `and`
is `False` where any operand is `False`, `True` where every operand is `True`, and
missing otherwise; `or` is `True` where any operand is `True`, `False` where every
operand is `False`, and missing otherwise; `not` keeps missing missing. The rule applies
only when an operand carries an option type; flat boolean operands, and a flat operand
broadcast across a ragged one, combine as today and never contribute a missing value.
The reduction's final fill of a missing row to `False` under `any` and `all` is
unchanged, so a row missing throughout is still never kept. ADR 0004 is amended in
place, not replaced, with a dated paragraph recording that the connectives are Kleene
over option types and why: `None | True` must be `True` for a disjunction over two ragged
paths to be reducible with `any`.

## Acceptance criteria

- [ ] On the AnnData engine, `and` and `or` over two ragged predicates whose matches fall
      on different elements of one row are pinned as direct ragged mask value lists and
      through `any` and `all`; the `or` case whose rows are all missing today is pinned
      with its Kleene values; `and` with one side `False` and the other missing is pinned
      as `False`; `not` is pinned to keep missing missing.
- [ ] Flat and flat-broadcast-into-ragged combinations keep their existing pins
      unchanged.
- [ ] The existing reduced-mask pins (`any`/`all` over an empty row is `False`) pass
      unchanged.
- [ ] ADR 0004 carries a dated amendment paragraph stating the connective rule and its
      reason; no new ADR is created.
- [ ] `uv run ruff check` and `uv run ruff format --check` pass on the changed files, and
      the AnnData backend test module passes.
