# Sidus Project Context

Use these rules for all work in this repository.

## Use global and local rules

- Always follow both global clinerules and local clinerules in this repository.
  These rules define implementation expectations for `circuss` and are specific
  to `circuss`; global clinerules should still be followed.

## Package architecture

- `sidus` is a spatial-omics Python package built around
  `SpatialData` and `AnnData` objects.
- Core package areas are `src/sidus/io`, `src/sidus/tools`,
  `src/sidus/plotting`, `src/sidus/analysis`, `src/sidus/externals`,
  `src/sidus/preprocessing`, `src/sidus/shared`, and `src/sidus/logging`.
- Package import intentionally imports `sidus.shared._spatialdata_patch` from
  `src/sidus/__init__.py` to patch SpatialData transforms. Do not remove,
  delay, or make this import optional unless the package design changes.
- Data loading is modality-driven (`visium`, `astropath`, `xenium`). Project
  loading is orchestrated by `LoadProject` in `src/sidus/io/sidus_io.py` through
  `LOADERS_MAPPING` and `LOADERS_ALLOWED_KWARGS`.

## Core data conventions

- Preserve table and element naming conventions based on `sampleid` prefixes,
  commonly `sampleid_<id>_<label>`.
- Use `sidus_element_label()` from `src/sidus/shared/utils/sdata_utils.py` and
  `resolve_elements()` from `src/sidus/tools/elements/_resolver.py` rather than
  creating parallel lookup logic.
- Loaders must call `update_sidus_attrs()` so tables carry `datatype_key`,
  `modality_key`, `merged_key`, and `sampleid_key` metadata in `uns`.
- Downstream code, especially `sidus.tools.handlers._tables.TablesHandler`,
  infers behavior from these attrs. Treat metadata drift as a breaking change.

## Preferred implementation patterns

- Keep public module functions as thin wrappers around classes when nearby code
  uses that pattern. Example: `analysis.metrics.score_vars()` delegates to
  `GetMetrics`.
- Prefer the typed handlers in `sidus.tools.handlers` (`ShapesHandler`,
  `PointsHandler`, `ImageHandler`, and `TablesHandler`) for behavior tied to
  SpatialData elements or tables.
- Avoid broad refactors in plotting modules such as `viz_*` and `hv_base` unless
  required by the task. These classes support both dynamic Panel widgets and
  static layout returns.
- Plot entry points live in `src/sidus/plotting/expose_plots.py`; interactive
  plotting code should call `ensure_backend()` where nearby code expects it.
- Public plotting compatibility wrappers (for legacy class names and renamed
  keyword arguments) should use reusable decorators from
  `sidus.logging.warnings` (`deprecated_class`, `deprecated_arg_name`) rather
  than ad hoc `warnings.warn(...)` logic.

## Finish criteria

Before completing a code change, verify that naming conventions, sidus table
attrs, public wrappers, tests, and related documentation still agree.
