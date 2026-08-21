# Stage 0 — rename the logical combinator `Join` → `Logical` ✅ COMPLETE

Part of the annotated-query-join plan; shared context (orientation §0, decisions §1, risks §12,
hand-off log §13) lives in `annotated-query-join.md`. Needs: nothing.

**Status: COMPLETE — commit `fea595b` (2026-08-21, branch `annotations-update`). Re-verified
2026-08-21: `tests/tools/query` 334 passed, doctests 24 passed, combined baseline 381 passed;
ruff clean; pylint 10.00; no `Join` identifiers in `tools/query` src or tests.** Kept below for
the record.

Pure rename + doc/cross-ref sweep; behavior identical.

`tools/query/_expr.py`: `_ClauseT.JOIN="join"` (`:64`) → `LOGICAL="logical"` (Stage 1 re-adds `JOIN`);
`walk_filtered` annotation (`:131`); `PredicateExpression.__and__/__or__/__invert__` (`:432-442`) build
`Logical`; `class Join(PredicateExpression)` (`:671`) → `class Logical`, `kind: Literal[_ClauseT.LOGICAL]`,
`_normalize_join` → `_normalize_operator`; keep the method name `safe_join` and its doctests (`Logical.safe_join`)
— option: rename to `Logical.combine` if Ben prefers, callers are only `Select._normalize_clause` (`:869-870`),
`_parser.py:102,132,134,168`, `_query.py:397`; unions (`:912-921`) `Predicate = Where | Logical | Agg`,
`Expression = Column | Alias | Where | Logical | Agg`; `model_rebuild` tuple (`:923`).
`_types.py` docstrings (`:62,67`); `_parser.py` import (`:27`), `safe_join` sites, docstrings (`:8,124`);
`_query.py` import (`:36`), `_clause_labels` (`:197`), `walk_query` annotation (`:259`), `masks_from_query`
(`:397`), docstrings ("a logical node flattens"); `_compiler.py` import (`:23`), `compile_join` (`:176-182`) →
`compile_logical(self, expr: Logical)`; `backends/_anndata.py` import (`:30`), `compile_join` (`:771`) →
`compile_logical` (keep "join axis" wording — it names the key axis); `dsl.py` `join()` (`:168-187`) →
`logical(operands, operator=LogicalOperator.AND)`, `and_/or_/not_` return `Logical`; `__init__.py` exports
`Logical`/`logical` (drop `Join`/`join`), module docstring (`:4`); `.claude/memories/query-module-map.md`.
Sweep: `grep -rn -E "\bJoin\b|\bjoin\(|compile_join" src/sidus/tools/query tests/tools/query` → no hits
(outcome note: one benign `str.join` hit remains — see `7e250ce` — and underscore-joined test names
evade `\b`, so also grep `def test_.*join`).

Tests (rename only): `tests/tools/query/test__expr.py` (`:22,42,332-336,373,483,527-537` — expected names
"Logical"/"logical", `TestJoinConstruction` → `TestLogicalConstruction`, `TestSafeJoin` keeps its name),
`test__parser.py:19,126,141`, `test__query.py:12,184`, `test__compiler.py:16,50-53,176`, `test_dsl.py:5,7,
47-80,109`, `backends/test__anndata.py:562` (`TestJoinEvaluation` → `TestLogicalEvaluation`; docstrings at
`:516-519,581,617-622` say "logical").

Verify: `uv run pytest tests/tools/query -q` (334 passed — the plan's original 340 was stale; six tests
were consolidated before the entry-point-ownership commit); `uv run pytest src/sidus/tools/query -q`
(24 doctests); `uv run pytest tests/tools/elements tests/tools/handlers tests/plotting/_spatial -q`;
`uv run ruff check src/sidus/tools/query tests/tools/query`; `uv run pylint src/sidus/tools/query tests/tools/query`.

Hand-off: `Logical(operands, operator, kind="logical")`, `Logical.safe_join`, `dsl.logical`, `and_/or_/not_`
unchanged, `BaseQueryCompiler.compile_logical`, `AnnDataCompiler.compile_logical`; nothing named `Join`.
