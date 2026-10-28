# Kleene connectives over option-typed ragged masks, recorded in ADR 0004

Type: build
Status: done
Blocked by: None
Skills: sidus-dataflow-management, sidus-pytest-conventions, sidus-documentation, domain-modeling, sidus-uv-commands

## What to build

An analyst writes `or_(where("a:x", 1), where("a:y", 2))` over two ragged paths whose
matches fall on different elements of one row, and `any` over it finds the row. The
logical evaluator combines option-typed ragged operands under three-valued logic: `and`
is `False` where any operand is `False`, `True` where every operand is `True`, and
missing otherwise; `or` is `True` where any operand is `True`, `False` where every
operand is `False`, and missing otherwise; `not` keeps missing missing. The rule applies
whenever a ragged operand carries an option type, and every operand takes part: a flat
operand broadcast across a ragged one is an always-present operand, so a flat `True`
decides `or` and a flat `False` decides `and` over a missing element. Combinations with
no option-typed operand combine as today.
The reduction's final fill of a missing row to `False` under `any` and `all` is
unchanged, so a row missing throughout is still never kept. ADR 0004 is amended in
place, not replaced, with a dated paragraph recording that the connectives are Kleene
over option types and why: `None | True` must be `True` for a disjunction over two ragged
paths to be reducible with `any`.

## Acceptance criteria

- [x] On the AnnData engine, `and` and `or` over two ragged predicates whose matches fall
      on different elements of one row are pinned as direct ragged mask value lists and
      through `any` and `all`; the `or` case whose rows are all missing today is pinned
      with its Kleene values; `and` with one side `False` and the other missing is pinned
      as `False`; `not` is pinned to keep missing missing.
- [x] Flat-only combinations keep their existing pins unchanged; a flat operand
      broadcast into an option-typed ragged one combines three-valued, pinned for `and`
      with a flat `False` and for `or` with a flat `True` over a row missing throughout,
      which `any` keeps.
- [x] The existing reduced-mask pins (`any`/`all` over an empty row is `False`) pass
      unchanged.
- [x] ADR 0004 carries a dated amendment paragraph stating the connective rule and its
      reason; no new ADR is created.
- [x] `uv run ruff check` and `uv run ruff format --check` pass on the changed files, and
      the AnnData backend test module passes.

## Comments

- 2026-10-28: the connective rule was extended after integration review so a flat
  operand combined with an option-typed ragged one also follows three-valued logic; the
  flat-broadcast and reduced-mask pins were updated and an `or` pin with a flat `True`
  over a fully missing row was added.
