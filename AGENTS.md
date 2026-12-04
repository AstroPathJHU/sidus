# Sidus Project Context

- `sidus` is a spatial-omics Python package built around `SpatialData` and `AnnData` objects.
- `src/sidus/__init__.py` imports `sidus.shared._spatialdata_patch` to patch SpatialData transforms, which enables non-linear spatial transformations. Keep this import eager and unconditional unless the package design changes.

## Data flow across subpackages

- **Load**: `io.sidus_io.LoadProject` / `load_project()` reads a project `samples.csv` (see `docs/design/schema`), builds `io.paths.*` path objects per sample, dispatches to `io.loaders.{astropath,visium,xenium}` via `LOADERS_MAPPING` / `LOADERS_ALLOWED_KWARGS`, and concatenates samples into one `SpatialData`.
- **Select**: user-facing APIs accept loose selectors (sample IDs, element labels, objects, mapping configs). `tools.elements` normalizes them into element requests (`_input_parsers` → `_request_parsers` → `_request_set`), and `resolve_elements()` (`_resolver.py`) returns `(sdata, elements, SpatialContext)`. `tools.elements.dsl` exports `image`, `label`, `point`, `shape`, and `table` for callers that build explicit requests.
- **Access**: `tools.handlers.ElementHandler` / `get_element_handler()` wraps that resolved output and exposes typed `images`, `labels`, `shapes`, `points`, `tables` handlers. The shapes and points handlers execute the element's plan through the query coordinator and return the annotated frame. `TablesHandler` reads the sidus attrs in `uns` to decide behavior; `TablesAnalyzer` is the base for table-backed analysis classes.
- **Query**: `tools._query` is a small immutable expression IR (`_expr.py`) built via the factories in `_dsl.py` (`col`, `where`, `select`, ...; re-exported from `sidus.tools`), wrapped by `Query` (`_query.py`), parsed/compiled (`_parser.py`, `_compiler.py`) and executed per relation by `backends/_anndata.py` (its evaluators in `_anndata_evaluators.py`) and `backends/_spatial_frame.py`, with `_coordinator.py` (`QueryCoordinator`) splitting a joined plan across the two engines. `tools.query()` (defined in `tools.query_api`, exported from `sidus.tools`) is the public entry point that runs a query through `ElementHandler.query`. Query errors live in `logging.exceptions._query`.
- **Plot**: `plotting.spatial_plots.SpatialPlot` / `SubPlots` plus the `ShowImage` / `ShowShapes` presets are the static entry points (layers in `plotting/_spatial`); `plotting.hv_plot` is the interactive holoviews/bokeh entry point (internals in `plotting/_hvplots`). All are re-exported from `sidus.plotting`; interactive code calls `ensure_backend()` where nearby code expects it.
- **Color**: `tools._colors` owns color resolution for plotting — `ColorSelector`, `ColorMapNormalizer` with its `DataFrame` and `Image` subclasses, `MultiChannelAsinhNorm`, and `ColorTransform` — configured by `ColorCONST` / `ColorShapes`. It is consumed by `plotting/_spatial/_shapes_styles.py` and `_images.py`; keep color decisions at this seam rather than in renderers.
- **Analyze**: `analysis.metrics` / `analysis.spatial` and `externals` (scanpy wrappers) consume handlers and resolved elements rather than raw `SpatialData` lookups.
- **Cross-cutting**: `shared._constants` (`SIDUSCONST`, `PathCONST`, `plotconst`, and the other `*CONST` dataclasses), `shared._enums`, `shared._features`, `shared._types`; `utils` (`sdata_utils`, `_tables`, `_array_utils`, `_images`, `_spatial`, `_math`); `logging.sidus_logger` and the exception hierarchy in `logging.exceptions` (`SidusTypeError` / `SidusValueError` bases). `shared._docs._docstring.interpd` performs `%{name}s` docstring substitution (matplotlib-style) — many public signatures document shared args this way, so keep placeholders intact when editing docstrings.
- **Tests**: fixtures live in `tests/conftest.py`. Synthetic data builders (`*Config` + `create_*`), static test data, and assertion helpers ship in `sidus.testing` (`src/sidus/testing/`), and the on-disk sample-tree builders in `sidus.testing.test_io`, so dependent packages build their tests from the same factories; runtime code never imports `sidus.testing`, and `import sidus` does not load it. `tests/_helpers_tests.py` holds only deprecated disk loaders over the on-disk sample fixtures under `tests/data/pt15` and `tests/data/pt19`. Dask runs synchronously and matplotlib uses `Agg` in tests.

## Core data conventions

- Preserve the `sampleid_<id>_<label>` naming convention for elements and tables.
- Use `sidus_element_label()` from `src/sidus/utils/sdata_utils.py` and `resolve_elements()` from `src/sidus/tools/elements/_resolver.py` rather than creating parallel lookup logic.
- Loaders must call `update_sidus_attrs()` (`src/sidus/utils/_tables.py`) so tables carry `datatype_key`, `modality_key`, `merged_key`, and `sampleid_key` metadata in `uns`. Downstream code, especially `sidus.tools.handlers._tables.TablesHandler`, infers behavior from these attrs. Treat metadata drift as a breaking change.
- Constants in `shared/_constants` dataclasses; exceptions in `logging/exceptions/` following the `SidusTypeError` / `SidusValueError` log-then-raise pattern; warnings via `WARN` + `logging.warnings`.

## Preferred implementation patterns

- Keep public module functions as thin wrappers around classes. Example: `analysis.metrics.score_vars()` delegates to `GetMetrics`.
- Prefer the typed handlers for behavior tied to SpatialData elements or tables: `ImageHandler`, `ShapesHandler`, `TablesHandler`, `PointsHandler`, and `TablesAnalyzer` from `sidus.tools.handlers`.

## Finish criteria

Before completing a code change, verify that naming conventions, sidus table attrs, public wrappers, tests, and related documentation still agree.

## Agent docs

- **Issue tracker**: issues and specs live as GitHub issues in the separate tracker repo `beng1290/sidus-tracker`, managed through the `gh` CLI. See `.agents/docs/issue-tracker.md`. When a spec or issue is named in a task, update the relevant spec or tickets before completing it.
- **Triage labels**: default vocabulary is `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `.agents/docs/triage-labels.md`.
- **Domain docs**: `.agents/GLOSSARY.md` holds the canonical vocabulary — terms to use in code and discussion. ADRs in `.agents/docs/adr/`. See `.agents/docs/domain.md`.

Documents within .agents/ (ADRs, domain docs, etc.) and the specs and tickets on the issue tracker are strictly for internal package development. Referencing them from package source or public documentation may inadvertently expose internal development materials as public-facing resources.

Issues and specs are only created upon request. Review the referenced markdown files before editing or creating.
