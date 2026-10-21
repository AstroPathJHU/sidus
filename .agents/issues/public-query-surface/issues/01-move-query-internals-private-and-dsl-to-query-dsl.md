# Move the query internals private and the DSL to `query_dsl`

Type: build
Status: ready-for-agent
Blocked by: None
Skills: sidus-dataflow-management, sidus-documentation, sidus-pytest-conventions, sidus-uv-commands

## What to build

A developer imports the query expression nodes, the `Query` wrapper, the engines, and
the coordinator from `sidus.tools._query`, and the DSL factories (`col`, `alias`, `agg`,
`where`, `logical`, `and_`, `or_`, `not_`, `join`, `select`, and, for now, the existing
`query` factory) from `sidus.tools.query_dsl`. Nothing else changes: every factory builds
the same node it builds today, the handlers, the element resolver, and the plot styles
keep their behavior, and the existing query, DSL, handler, element, and plotting tests
pass on the new paths without changes to what they assert.

This is the mechanical prefactor that frees the name `sidus.tools.query` for the
executing function (ticket 04). No compatibility shim is added, since the old package
name is about to be reused by that function.

## Acceptance criteria

- [ ] The query subpackage is renamed to the private `_query` package and the DSL module
      is moved out of it to `sidus.tools.query_dsl`, with the version history preserved
      (a move, not a copy).
- [ ] The private package's public names drop the factory re-exports and its module
      docstring describes the factories as living in `query_dsl`.
- [ ] Every source import of the old package path, in the handlers, the element
      resolver modules, and the spatial plot styles, points at the private package; no
      module in the private package imports `query_dsl`, so `uv run python -c "import
      sidus.tools._query, sidus.tools.query_dsl"` succeeds without a cycle.
- [ ] Docstring cross-references to the old DSL location in the expression IR, the
      parser, and the coordinator doctest resolve to `query_dsl`.
- [ ] The query test directory is moved to the private-package naming used elsewhere in
      the test tree, the DSL tests move to a test module for `query_dsl` beside the other
      tools tests, and every test import follows; the full `tests/tools` and
      `tests/plotting` selections pass under `uv run pytest`.
- [ ] The query bullet in `AGENTS.md` names the private package for the internals and
      `query_dsl` for the factories.
- [ ] A grep of `src`, `tests`, and `AGENTS.md` for the old package path finds nothing;
      ADRs are left as written.
- [ ] `uv run ruff check` and `uv run ruff format --check` pass on every touched path.
