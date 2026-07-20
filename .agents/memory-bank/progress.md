# Progress

## Current Status

The initial Memory Bank has been created for the repository. It documents the
observed project purpose, product context, active work context, architecture
patterns, technical setup, and verification notes.

## What Works

- Repository source layout is identifiable under `src/sidus/`.
- Tests are organized under `tests/` by package domain.
- Documentation is organized under `docs/` with Sphinx, AutoAPI, and example
  notebooks.
- Project-level loading exists through `LoadProject` and `load_project()`.
- Modality-specific loading support exists for AstroPath, Visium, and Xenium.
- Element resolution and typed handler systems exist for SpatialData elements
  and tables.
- Plotting and analysis APIs are organized around class-backed implementation
  patterns with public wrapper functions.

## Memory Bank Files Created

- `projectbrief.md`: repository identity, purpose, scope, and constraints.
- `productContext.md`: user-facing problems, expected experience, data
  organization, docs, and contribution context.
- `activeContext.md`: current task state, recent observations, active rules,
  important project patterns, and immediate next steps.
- `systemPatterns.md`: architecture, loader, resolver, handler, plotting,
  analysis, metadata, transform, and testing patterns.
- `techContext.md`: language, packaging, dependencies, tooling, docs stack,
  environment rules, and important paths.
- `progress.md`: status, verification notes, and maintenance guidance.

## Known Issues and Cautions

- `README.md` badges mention Python 3.11, 3.12, and 3.13, while
  `pyproject.toml` currently requires Python `>=3.12, <3.14`. Treat
  `pyproject.toml` as the packaging source of truth unless asked to reconcile
  the discrepancy.
- No conda environment was resolved for this docs-only task, and no Python,
  pytest, pre-commit, or package-dependent commands were run.
- Because this task only created documentation-style Memory Bank files, package
  tests were not run.

## Verification Performed

Evidence inspected before creating this Memory Bank included:

- `pyproject.toml`
- `README.md`
- `Agents.md`
- `docs/intro/introduction.rst`
- `docs/design/library_design.rst`
- `docs/design/schema/data_organization_schema.rst`
- `docs/intro/contributing.rst`
- `docs/conf.py`
- `src/sidus/__init__.py`
- `src/sidus/io/sidus_io.py`
- `src/sidus/shared/_constants/__init__.py`
- Code definition summaries for key source and test directories:
  - `src/sidus/io`
  - `src/sidus/io/loaders`
  - `src/sidus/io/paths`
  - `src/sidus/tools`
  - `src/sidus/tools/elements`
  - `src/sidus/tools/handlers`
  - `src/sidus/shared/utils`
  - `src/sidus/plotting`
  - `src/sidus/analysis`
  - `tests`

Final file-list and repository-status verification should be performed after
all files are written.

## What's Left to Build

For the Memory Bank task:

- Verify `.agents/memory-bank/` contains all six required core files.
- Check repository status and report that only Memory Bank files were added.

For future repository work:

- Keep this Memory Bank synchronized after significant architecture, loader,
  handler, plotting, docs, or test workflow changes.
- Update `activeContext.md` after each substantial task with recent decisions,
  current focus, and next steps.
- Update `systemPatterns.md` when major package architecture or data-flow
  patterns change.
- Update `techContext.md` when dependencies, tooling, Python requirements,
  conda environment instructions, or documentation build setup change.

## Maintenance Guidance

- At the start of future tasks, read all six core Memory Bank files.
- When adding new loaders or modality behavior, document changes in
  `systemPatterns.md`, `techContext.md` if dependencies or commands change, and
  `activeContext.md` for current decisions.
- When changing tests or CI-related expectations, update `techContext.md` and
  `progress.md`.
- Keep facts grounded in inspected repository files rather than inferred
  intentions.