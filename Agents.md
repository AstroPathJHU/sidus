# Sidus Project Context

Use these rules for work in this repository.

## Use global and local rules

- These rules define implementation expectations specific to `sidus`.

## Package architecture

- `sidus` is a spatial-omics Python package built around `SpatialData` and
  `AnnData` objects.
- Core package areas are:
  - `src/sidus/io`
  - `src/sidus/tools`
  - `src/sidus/plotting`
  - `src/sidus/analysis`
  - `src/sidus/externals`
  - `src/sidus/preprocessing`
  - `src/sidus/shared`
  - `src/sidus/logging`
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
- For Sidus element resolver/config/test tasks under `src/sidus/tools/elements/`
  or `tests/tools/elements/`, do not load `sidus-loader-modality` unless the
  requested change explicitly affects data loaders, modality support,
  `LoadProject`, path reference classes, or loader kwargs.

## Preferred implementation patterns

- Keep public module functions as thin wrappers around classes. Example:
  `analysis.metrics.score_vars()` delegates to
  `GetMetrics`.
- Prefer the typed handlers in `sidus.tools.handlers` (`ShapesHandler`,
  `PointsHandler`, `ImageHandler`, and `TablesHandler`) for behavior tied to
  SpatialData elements or tables.
- Plot entry points live in `src/sidus/plotting/expose_plots.py`; interactive
  plotting code should call `ensure_backend()` where nearby code expects it.
- When an input-classification defect originates in a shared predicate or helper, fix it at that shared seam; do not add a model-local guard solely to compensate.

## scope whitespace checks in dirty worktrees

When unrelated edits are present, run git diff --check -- <intended files> first. Report broad-worktree whitespace findings separately; do not treat them as failures of the current task.

## require useful progress checkpoints

For multi-step tasks, report after the baseline and after the first edited file. A controller may interrupt only after two checks with neither a repository change nor a progress report.



## Finish criteria

Before completing a code change, verify that naming conventions, sidus table
attrs, public wrappers, tests, and related documentation still agree.
