# Sidus Project Context

Use these rules for work in this repository.

## Use global and local rules

- These rules define implementation expectations specific to `sidus`.

## Skills to invoke

- `sidus-python-conventions`: preferred Python conventions and best practices.
- `sidus-documentation`: documentation conventions and best practices. Includes type hint guidelines.
- `sidus-pytest-conventions`: test documentation, pytest fixtures, data factories, synchronous Dask tests, mocking boundaries, and test docstrings (precedence over `sidus-documentation` for test docstrings).
- `create-example-notebook`: use when creating example notebooks for the package documentation.
- `sidus-deprecation-decorator`: deprecation decorators and warning transport.
- `spatial-coordinate-systems`: spatial extents, coordinate systems, raster grids, transforms, pixel-center conventions, and resampling domains.
- Loader work (`src/sidus/io/`): repo skill `.agents/skills/sidus-loader-modality`.

## Commands

The project is `uv` managed; always run tools with `uv run ...`.

- Environment: `uv sync --no-default-groups --group test` (add `--group docs` or `--group dev` as needed).
- Tests: `uv run pytest tests` (root `pytest` also runs `--doctest-modules` over `src/`; run `uv run pytest src/sidus` for doctests alone).
  - Single test: `uv run pytest tests/tools/query/test__query.py::test_name`.
  - Skip slow tests: `uv run pytest tests -m "not slow"`.
  - Warnings are errors (`filterwarnings = error`); add a targeted `ignore:` entry in `pyproject.toml` rather than suppressing in code.
  - Coverage: `uv run pytest tests --cov=src/sidus`.
- Format/lint (tool settings live in `pyproject.toml` and `.flake8`; CI and pre-commit run the same checks):
  - CI on PRs to `main`: `uv run black . --check`, `uv run ruff format --check src tests`, `uv run flake8 .`, `uv run pylint src/ tests/`, `uv run ruff check src tests`
  - pre-commit runs black, flake8, `ruff check` / `ruff format` (`src/`, `tests/`) on commit and `pylint src/ tests/` on push. Line length is 95 (black/ruff), 100 (pylint/flake8).
- Run the smallest suite of tests for code affected by the change. Only run the full suite unless changes impact multiple sources across the package.
- Do not try to build the documentation unless specifically requested (10-20 minute build time). Docs are auto-api & sphinx - use Google docstrings.

## Package architecture

- `sidus` is a spatial-omics Python package built around `SpatialData` and `AnnData` objects.
- Core package areas are:
  - `src/sidus/io`
  - `src/sidus/tools`
  - `src/sidus/plotting`
  - `src/sidus/analysis`
  - `src/sidus/externals`
  - `src/sidus/preprocessing`
  - `src/sidus/shared`
  - `src/sidus/logging`
- Package import intentionally imports `sidus.shared._spatialdata_patch` from `src/sidus/__init__.py` to patch SpatialData transforms. Do not remove, delay, or make this import optional unless the package design changes. Enables support for non-linear spatial transformations.

## Data flow across subpackages

- **Load**: `io.sidus_io.LoadProject` / `load_project()` reads a project `samples.csv` (see `docs/design/schema`), builds `io.paths.*` path objects per sample, dispatches to `io.loaders.{astropath,visium,xenium}` via `LOADERS_MAPPING` / `LOADERS_ALLOWED_KWARGS`, and concatenates samples into one `SpatialData`. Elements and tables are named `sampleid_<id>_<label>`.
- **Select**: user-facing APIs accept loose selectors (sample IDs, element labels, objects, mapping configs). `tools.elements` normalizes them into element requests (`_input_parsers` → `_request_parsers` → `_request_set`) and `resolve_elements()` (`_resolver.py`) returns `(sdata, elements, SpatialContext)`.
- **Access**: `tools.handlers.ElementHandler` / `get_element_handler()` wraps that resolved output and exposes typed `images`, `labels`, `shapes`, `points`, `tables` handlers. `TablesHandler` reads the sidus attrs in `uns` to decide behavior.
- **Query**: `tools.query` is a small immutable expression IR (`_expr.py`) built via `dsl.py` factories, wrapped by `Query` (`_query.py`), parsed/compiled (`_parser.py`, `_compiler.py`) and executed by `backends/_anndata.py`. Query errors live in `logging.exceptions._query`.
- **Plot / analyze**: `plotting.spatial_plots.SpatialPlot`/`SubPlots` (static, layers in `plotting/_spatial`) and `plotting.hv_plot` (interactive holoviews/bokeh, `ensure_backend()`), `analysis.metrics`/`analysis.spatial`, and `externals` (scanpy wrappers) all consume handlers/resolved elements rather than raw `SpatialData` lookups.
- **Cross-cutting**: `shared._constants` (`SIDUSCONST`, `PathCONST`, plot constants), `shared._enums`, `shared._types`; `logging.sidus_logger` and the exception hierarchy in `logging.exceptions` (`SidusTypeError`/`SidusValueError` bases); `shared._docs._docstring.interpd` performs `%{name}s` docstring substitution (matplotlib-style) — many public signatures document shared args this way, so keep placeholders intact when editing docstrings.
- Tests: fixtures and synthetic data builders live in `tests/conftest.py`, `tests/_factories.py`, `tests/_helpers_tests.py`; on-disk sample fixtures under `tests/data/pt15`, `tests/data/pt19`. Dask runs synchronously and matplotlib uses `Agg` in tests.

## Core data conventions

- Preserve table and element naming conventions based on `sampleid` prefixes, commonly `sampleid_<id>_<label>`.
- Use `sidus_element_label()` from `src/sidus/utils/sdata_utils.py` and `resolve_elements()` from `src/sidus/tools/elements/_resolver.py` rather than creating parallel lookup logic.
- Loaders must call `update_sidus_attrs()` (`src/sidus/utils/_tables.py`) so tables carry `datatype_key`, `modality_key`, `merged_key`, and `sampleid_key` metadata in `uns`. Downstream code, especially `sidus.tools.handlers._tables.TablesHandler`, infers behavior from these attrs. Treat metadata drift as a breaking change.
- constants in `shared/_constants` dataclasses; exceptions in `logging/exceptions/` following the `SidusTypeError`/`SidusValueError` log-then-raise pattern; warnings via `WARN` + `logging.warnings`.
- real objects via fixtures/factories, `mocker` not `monkeypatch`, parametrize, `caplog` on logger `sidus` for logger-routed warnings/deprecations.

## Preferred implementation patterns

- Keep public module functions as thin wrappers around classes. Example: `analysis.metrics.score_vars()` delegates to `GetMetrics`.
- Prefer the typed handlers in `sidus.tools.handlers` (`ShapesHandler`, `PointsHandler`, `ImageHandler`, and `TablesHandler`) for behavior tied to SpatialData elements or tables.
- Plot entry points are `src/sidus/plotting/spatial_plots.py` (`SpatialPlot`, `SubPlots`) and `src/sidus/plotting/hv_plot.py` (holoviews plots), re-exported from `sidus.plotting`; interactive plotting code should call `ensure_backend()` where nearby code expects it.
- When an input-classification defect originates in a shared predicate or helper, fix it at that shared seam; do not add a model-local guard solely to compensate.

## Finish criteria

Before completing a code change, verify that naming conventions, sidus table attrs, public wrappers, tests, and related documentation still agree.

## Memory

Context for active work is in `.claude/memories/` and plans in `.claude/plans/`. When anything in the memories state changes the main agent should update memories and/or plans before completing the task.