# Move the DSL into the private query package and the function into `query_api`

Type: build
Status: ready-for-agent
Blocked by: None
Skills: sidus-dataflow-management, sidus-documentation, sidus-pytest-conventions, sidus-uv-commands

## What to build

A developer writes `from sidus.tools import query, col, where, select` and has the
executing function and every DSL factory from one place. The factories (`col`, `alias`,
`agg`, `where`, `logical`, `and_`, `or_`, `not_`, `join`, `select`) live in a private DSL
module inside the private query package, re-exported from that package and from
`sidus.tools`; the executing function keeps the name `query` and lives in a public
query-API module under `sidus.tools`. The `query_dsl` module no longer exists and nothing
imports it. Every factory builds the node it builds today, `query` returns what it returns
today, and the existing query, DSL, handler, element, utils, and plotting tests pass on
the new paths without changes to what they assert.

This is the mechanical prefactor for the mask split (ticket 03). No shim is kept.

## Acceptance criteria

- [x] The factories are moved, not copied, into a private DSL module of the private
      query package, keeping their signatures, docstrings, and doctests; the private
      package's public names include them and its module docstring no longer points at
      `query_dsl`.
- [x] `sidus.tools` exports the factories beside `query`, and `query` is defined in a
      public query-API module under `sidus.tools`; the `query_dsl` module is deleted.
- [x] `uv run python -c "import sidus.tools._query, sidus.tools.query_api"` succeeds
      without a cycle, and no module in the private package imports the handlers.
- [x] Every import of the old module follows: the query, plotting, utils, and handler
      tests; the coordinator doctest; the IR, parser, and private-package docstrings; the
      shared docstring substitutions. Cross-references resolve to the public re-export on
      `sidus.tools`.
- [x] The DSL test module moves under the private package's test directory with its
      assertions unchanged, and the public-function tests move to a test module named for
      the query-API module beside the other tools tests.
- [x] The tutorials landing card and the query bullet of `AGENTS.md` name `sidus.tools`
      as the factories' home. The selecting-data notebook is not touched; it is updated
      in a separate task.
- [x] `uv run pytest tests/tools tests/plotting tests/utils` passes, and ruff check and
      format pass on every touched file.
