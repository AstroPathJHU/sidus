# System Patterns

## High-Level Architecture

`sidus` is a `src/`-layout Python package organized by functional domain. The
core runtime model centers on `SpatialData` containers and `AnnData` tables.
Loaders populate SpatialData elements and tables; shared metadata conventions
allow tools, handlers, plotting classes, and analysis utilities to operate
consistently across samples and modalities.

```mermaid
flowchart TD
    Paths[Path models<br/>sidus.io.paths] --> Loaders[Modality loaders<br/>sidus.io.loaders]
    Loaders --> SData[SpatialData + AnnData tables]
    SData --> Resolver[Element resolver<br/>sidus.tools.elements]
    Resolver --> Handlers[Typed handlers<br/>sidus.tools.handlers]
    Handlers --> Plotting[Plotting interfaces<br/>sidus.plotting]
    Handlers --> Analysis[Analysis utilities<br/>sidus.analysis]
    Shared[Shared constants, attrs,<br/>utils, SpatialData patch] --> Loaders
    Shared --> Resolver
    Shared --> Handlers
    Shared --> Plotting
```

## Project Loading Pattern

- `src/sidus/io/sidus_io.py` defines `BaseProject`, `LoadProject`, and public
  `load_project()`.
- `LoadProject` uses `LOADERS_MAPPING` to dispatch modality-specific loading:
  - `astropath` -> `load_astropath`
  - `visium` -> `load_visium`
  - `xenium` -> `load_xenium`
- `LOADERS_ALLOWED_KWARGS` limits which project/sample CSV kwargs are passed to
  each loader.
- `ProjectSpatialPaths` resolves project-level and sample-level paths.
- Loaded samples are concatenated with `spatialdata.concatenate`.
- Optional table merging uses `_get_table_groups()` and `concat_tables()` from
  `sidus.shared.utils._tables`.

## Loader and Path Pattern

- `sidus.io.paths` defines path reference classes:
  - `ProjectSpatialPaths`
  - `SampleSpatialPaths`
  - `AstroPathMxFSpatialPaths`
  - `VisiumSpatialPaths`
  - `XeniumSpatialPaths`
- `sidus.io.loaders` defines modality-specific sample classes:
  - `AstroSample`
  - `VisiumSample`
  - `XeniumSample`
- Image and transform loading are factored into reader-style classes in
  `_images.py` and `_transforms.py`, including support for DataArray, DataTree,
  NIFTI, NDPI, OME-Zarr, and OME-Zarr displacement fields.

## Element Resolution Pattern

- `sidus.tools.elements` models requested and resolved SpatialData elements.
- `DataElementType` classifies images, shapes, points, labels, and tables.
- `ElementRequest`, `ElementRequestSet`, `ElementCandidate`, query config
  classes, and parser classes normalize and validate user element requests.
- `ElementResolver` and `resolve_elements()` turn normalized inputs into
  resolved element objects.
- Existing resolver utilities should be reused rather than bypassed.

## Handler Pattern

- `sidus.tools.handlers` provides typed accessors over resolved elements:
  - `ElementHandler`
  - `DataHandlerBase`
  - `ShapesHandler`
  - `PointsHandler`
  - `ImageHandler`
  - `TablesHandler`
  - `TablesFilter`
  - `TablesAnalyzer`
- Handlers centralize element lookup, coordinate-system context, bounds,
  transformations, table filtering, and table iteration.
- Downstream plotting and analysis should prefer these handlers for behavior
  tied to SpatialData elements or tables.

## Plotting Pattern

- Plot entry points live in `src/sidus/plotting/expose_plots.py`.
- `ensure_backend()` activates the expected Holoviews backend where needed.
- Plotting implementation classes include:
  - `SpatialPlot` and `SubPlots` for spatial layers.
  - `HVRenderBase`, `ParamUtils`, `ParamPlotBase`, and `HVSDataPlotBase` for
    Holoviews/Panel rendering patterns.
  - `MetricsPlot`, `ScatterPlot`, `CompositeHeatmap`, and `PCAHeatmap` for
    table-driven interactive plots.

## Analysis Pattern

- `src/sidus/analysis/metrics.py` defines `GetMetrics`, which extends
  `TablesAnalyzer`.
- Public functions such as `score_vars()` and `count_vars()` are thin wrappers
  around `GetMetrics` methods. Preserve this wrapper pattern for public APIs.

## Shared Metadata Pattern

- `sidus.shared.utils._tables.update_sidus_attrs()` stores Sidus metadata on
  `AnnData.uns`.
- Important metadata keys include datatype, modality, merged state, and
  sampleid.
- `TablesHandler` and other downstream utilities infer behavior from this
  metadata, so loaders and table operations must keep it synchronized.

## Spatial Transform Pattern

- `sidus.shared._spatialdata_patch` is imported during package import to patch
  SpatialData transform behavior. This import is intentional and should remain
  in `src/sidus/__init__.py`.
- `sidus.tools.apply_transforms` includes point, image, geometry, GeoDataFrame,
  and Dask DataFrame transform utilities.
- Spatial extent, bounding boxes, coordinate-system consistency, image
  properties, and output domains are handled through shared utilities and
  handlers.

## Testing Pattern

- Tests mirror package domains under `tests/analysis`, `tests/externals`,
  `tests/io`, `tests/plotting`, `tests/shared`, and `tests/tools`.
- Common fixtures and synthetic object builders live in `tests/conftest.py`,
  `tests/_factories.py`, `_data.py`, and `_helpers_tests.py`.
- Focused tests exist for element resolver/config/parser behavior under
  `tests/tools/elements/` and for handlers under `tests/tools/handlers/`.