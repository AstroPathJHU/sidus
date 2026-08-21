---
name: query-docs-tests-conventions
description: How to execute query-module docs/tests work — skills, commands, baselines, fixtures, hard constraints, and Ben's 2026-08-14 test-style rulings (no objects in param blocks, one-line docstrings, one home per behavior)
metadata:
  type: project
---

# Query docs+tests conventions

Invoke `sidus-documentation` (docstrings/type hints) and `sidus-pytest-conventions`
(tests) FIRST — they are the authority. Below is the module-specific delta.

**Terminology (Ben):** the keyword arguments that locate a column (`table_key`,
`layer_name`, `id_column`, ...) are **"field inputs"** (or "column fields"), never
"coordinates". Keep docstrings simple and limited-jargon.

## Ben's test-style rulings (2026-08-14) — these supersede older patterns

- **No expression/node/class construction and no lambdas inside `pytest.param`
  blocks** — including the zero-arg-factory `lambda:` pattern the pytest skill
  once blessed. Pass primitives or sentinel keys; build objects in the test body.
  Pattern references: `tests/tools/elements/test__request_set.py` and
  `tests/tools/query/test__expr.py::TestAsProjection::test_every_accepted_projection_shape_builds`.
- **One-line test docstrings** (at most +1-2 lines when strictly necessary). No
  change-log/"Regression:"/"Previously" paragraphs, no essays, no large comment
  blocks standing in for docstrings — tests must be scannable.
- **Each behavior asserted once, at the layer that owns it:** IR
  validation/canonicalization → `test__expr`; raw grammar → `test__parser`; dsl
  factories prove forwarding only → `test_dsl`; evaluation/compile errors →
  `backends/test__anndata`; facade behavior (root building, provenance,
  labels/fields, kwargs folding, sampleid, mask passthrough) → `test__query`.
  Consolidating at the query/compiler level is acceptable when it is simpler.
  Do not re-assert input/output shapes at every layer.
- **Entry-point ownership (Ben, 2026-08-14):** an entry point tests only the
  behavior it ADDS, never what it passes through. `AnnDataEngine.execute(x)` ≡
  `engine.compile(x)(table)` ≡ `select_data(x, mask=None)` — one path, three
  spellings, so each expression shape is asserted through exactly one of them
  (`test__base` pins the delegation). `select_masks` owns only its `None` return
  and `validate_mask_query`; `select_data` owns only the `mask=` branch; the
  `Query` facade gets one smoke test per execution method plus what only it does
  (column-prepend, kwargs folding, safe_join, sampleid). Backend tests never
  reach up through `Query`; facade tests never re-derive evaluation results.
- **A code-path is exercised once, not per container/feature:** when a matrix of
  inputs (storage containers, features) converges on one code path, iterate it
  through ONE representative read (Ben chose the whole-layer read for the
  container matrix); mirrored pass/fail cases of one expression tree merge into
  one parametrized matrix whose rows carry expected-values-or-error.
- Param-block clarification (Ben's own edits, `eeb384a`/`882620e`): plain
  raw-grammar dicts/lists ARE fine inline in `pytest.param` blocks — the
  no-objects rule targets constructed IR/expression nodes and lambdas. Test
  classes are ordered to match source construction order.
- Multiple related raises may share one test with brief `#` comments (Ben's
  preferred consolidation, e.g. `test_dsl.py` rejection tests).
- Pylint gate: `too-many-lines` max is 1000 per module — passing since Ben's
  manual pass (`882620e`). Active spec:
  `.claude/plans/query-outstanding-issues.md` §6 (entry-point ownership pass).

## Doctests — executable, public facades only

pyproject sets `--doctest-modules`; doctests must need no fixtures. `Examples:`
go ONLY on the public facade (dsl factories, `_expr.py` IR nodes, `_types.py`,
`Query`). Private implementations (`_parser`, `_compiler`, `QueryNormalizer`,
`backends/`) get regular tests, no doctests. "All doctests pass" is the
invariant, not the count.

## Commands (repo root, always via uv)

- Tests: `uv run pytest tests/tools/query -q` — baseline **334 passed**
  (re-verified 2026-08-20; the §6 entry-point ownership pass is committed, and
  the older 340 count is stale).
- Doctests: `uv run pytest src/sidus/tools/query -q` — all pass is the invariant.
- Coverage: `uv run pytest tests/tools/query --cov=src/sidus/tools/query
  --cov-report=term-missing -q` — MUST use the path form; the module form imports
  sidus before conftest and fails on an xarray accessor warning. Baseline 99%;
  the ONLY misses are the intentional `_expr.py` 531-532, `_query.py` 154, and
  `_utils.py` 39 (the same three branches as pre-cleanup, renumbered/relocated
  2026-08-21; `_anndata.py` is 100%). Treat any new miss as a deleted sole
  owner and reinstate at the owning layer.
- Lint: `uv run ruff check src/sidus/tools/query tests/tools/query` — clean.
  `uv run pylint tests/tools/query` — clean (gate closed at 882620e).
- Decorator-time errors: `uv run pytest tests/tools/query --collect-only -q`.

## Fixtures (reuse; no ad-hoc ones)

- `mock_adata` (`tests/conftest.py`): `X = arange(12).reshape(4, 3)`, layer
  `"normalized" = arange(100, 112)`, `var_names ["var1","var2","var3"]`,
  `obs_names ["obs1".."obs4"]`, obs `group ["A","B","A","C"]` / `score [1,2,3,4]`
  / `shared`, var `feature_type ["rna","protein","rna"]` /
  `gene_id ["ENSG1","AB1","ENSG2"]` / `shared`, uns sampleid key `"sampleid"`,
  sample `"test"`.
- `mock_adata_awkward` (`tests/conftest.py`): ragged `obsm['awk']`, row lengths
  `[1, 2, 3, 0]`, values from `AwkArrayConfig(seed=42)`.
- Builders in `tests/_factories.py`; static data in `tests/_data.py`; helpers in
  `tests/_helpers_tests.py`.

## Hard constraints for docs/tests-only stages

1. Docstrings + type hints + tests ONLY; zero behavior changes to src. When a
   docstring is wrong about behavior, document what the code DOES — unless the
   mismatch is listed in `.claude/plans/query-outstanding-issues.md`; leave that
   prose neutral (the fix is a pending decision).
2. Run only the commands above — not the elements/handlers/plotting suites.
3. End state: tests + doctests pass, ruff clean, `git diff src/` shows only
   docstrings/annotations.
4. Do NOT commit. Ben reviews the diff after each stage.
5. Do not write tests (xfail included) for open behaviors in the outstanding-issues
   plan. A NEW mismatch not listed there: stop and ask Ben before pinning.
6. Tests touch private members only when no public route reaches the branch; add
   `# pylint: disable=protected-access` at the top of the file when they do.

Related: [[query-module-map]]
