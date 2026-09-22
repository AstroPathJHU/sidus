# Sidus Project Context

- `sidus` is a spatial-omics Python package built around `SpatialData` and `AnnData` objects.
- `src/sidus/__init__.py` imports `sidus.shared._spatialdata_patch` to patch SpatialData transforms, which enables non-linear spatial transformations. Keep this import eager and unconditional unless the package design changes.

## Data flow across subpackages

- **Load**: `io.sidus_io.LoadProject` / `load_project()` reads a project `samples.csv` (see `docs/design/schema`), builds `io.paths.*` path objects per sample, dispatches to `io.loaders.{astropath,visium,xenium}` via `LOADERS_MAPPING` / `LOADERS_ALLOWED_KWARGS`, and concatenates samples into one `SpatialData`.
- **Select**: user-facing APIs accept loose selectors (sample IDs, element labels, objects, mapping configs). `tools.elements` normalizes them into element requests (`_input_parsers` → `_request_parsers` → `_request_set`), and `resolve_elements()` (`_resolver.py`) returns `(sdata, elements, SpatialContext)`. `tools.elements.dsl` exports `image`, `label`, `point`, `shape`, and `table` for callers that build explicit requests.
- **Access**: `tools.handlers.ElementHandler` / `get_element_handler()` wraps that resolved output and exposes typed `images`, `labels`, `shapes`, `points`, `tables` handlers. `TablesHandler` reads the sidus attrs in `uns` to decide behavior; `TablesAnalyzer` is the base for table-backed analysis classes.
- **Query**: `tools.query` is a small immutable expression IR (`_expr.py`) built via `dsl.py` factories, wrapped by `Query` (`_query.py`), parsed/compiled (`_parser.py`, `_compiler.py`) and executed by `backends/_anndata.py`. Query errors live in `logging.exceptions._query`.
- **Plot**: `plotting.spatial_plots.SpatialPlot` / `SubPlots` plus the `ShowImage` / `ShowShapes` presets are the static entry points (layers in `plotting/_spatial`); `plotting.hv_plot` is the interactive holoviews/bokeh entry point (internals in `plotting/_hvplots`). All are re-exported from `sidus.plotting`; interactive code calls `ensure_backend()` where nearby code expects it.
- **Color**: `tools._colors` owns color resolution for plotting — `ColorSelector`, `ColorMapNormalizer` with its `DataFrame` and `Image` subclasses, `MultiChannelAsinhNorm`, and `ColorTransform` — configured by `ColorCONST` / `ColorShapes`. It is consumed by `plotting/_spatial/_shapes_styles.py` and `_images.py`; keep color decisions at this seam rather than in renderers.
- **Analyze**: `analysis.metrics` / `analysis.spatial` and `externals` (scanpy wrappers) consume handlers and resolved elements rather than raw `SpatialData` lookups.
- **Cross-cutting**: `shared._constants` (`SIDUSCONST`, `PathCONST`, `plotconst`, and the other `*CONST` dataclasses), `shared._enums`, `shared._features`, `shared._types`; `utils` (`sdata_utils`, `_tables`, `_images`, `_spatial`, `_math`); `logging.sidus_logger` and the exception hierarchy in `logging.exceptions` (`SidusTypeError` / `SidusValueError` bases). `shared._docs._docstring.interpd` performs `%{name}s` docstring substitution (matplotlib-style) — many public signatures document shared args this way, so keep placeholders intact when editing docstrings.
- **Tests**: fixtures, synthetic data builders, and static test data live in `tests/conftest.py`, `tests/_factories.py`, `tests/_helpers_tests.py`, and `tests/_data.py`; on-disk sample fixtures under `tests/data/pt15` and `tests/data/pt19`. Dask runs synchronously and matplotlib uses `Agg` in tests.

## Core data conventions

- Preserve the `sampleid_<id>_<label>` naming convention for elements and tables.
- Use `sidus_element_label()` from `src/sidus/utils/sdata_utils.py` and `resolve_elements()` from `src/sidus/tools/elements/_resolver.py` rather than creating parallel lookup logic.
- Loaders must call `update_sidus_attrs()` (`src/sidus/utils/_tables.py`) so tables carry `datatype_key`, `modality_key`, `merged_key`, and `sampleid_key` metadata in `uns`. Downstream code, especially `sidus.tools.handlers._tables.TablesHandler`, infers behavior from these attrs. Treat metadata drift as a breaking change.
- Constants in `shared/_constants` dataclasses; exceptions in `logging/exceptions/` following the `SidusTypeError` / `SidusValueError` log-then-raise pattern; warnings via `WARN` + `logging.warnings`.
- Tests use real objects via fixtures and factories, `mocker` not `monkeypatch`, parametrization, and `caplog` on logger `sidus` for logger-routed warnings and deprecations.

## Preferred implementation patterns

- Keep public module functions as thin wrappers around classes. Example: `analysis.metrics.score_vars()` delegates to `GetMetrics`.
- Prefer the typed handlers for behavior tied to SpatialData elements or tables: `ImageHandler`, `ShapesHandler`, `TablesHandler`, and `TablesAnalyzer` from `sidus.tools.handlers`; `PointsHandler` from `sidus.tools.handlers._annotated`.
- When an input-classification defect originates in a shared predicate or helper, fix it at that shared seam.

## Finish criteria

Before completing a code change, verify that naming conventions, sidus table attrs, public wrappers, tests, and related documentation still agree.

## Agent docs

- **Issue tracker**: issues live as local markdown files under `.agents/issues/<feature-slug>/`. See `.agents/docs/issue-tracker.md`. Context for active work lives in these feature directories (`spec.md`, `context.md`, `issues/NN-*.md`); when work changes their state, update the relevant spec or tickets before completing the task.
- **Triage labels**: default vocabulary is `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `.agents/docs/triage-labels.md`.
- **Domain docs**: `.agents/CONTEXT.md` holds the canonical vocabulary — terms to use in code and discussion. ADRs in `.agents/docs/adr/`. See `.agents/docs/domain.md`.
