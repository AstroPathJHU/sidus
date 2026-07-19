# Sidus Project Context

Use these rules for all work in this repository.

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

## Preferred implementation patterns

- Keep public module functions as thin wrappers around classes. Example:
  `analysis.metrics.score_vars()` delegates to
  `GetMetrics`.
- Prefer the typed handlers in `sidus.tools.handlers` (`ShapesHandler`,
  `PointsHandler`, `ImageHandler`, and `TablesHandler`) for behavior tied to
  SpatialData elements or tables.
- Plot entry points live in `src/sidus/plotting/expose_plots.py`; interactive
  plotting code should call `ensure_backend()` where nearby code expects it.


## Conda environment selection

For commands that need a conda environment, resolve `<conda-env>` before running
the command:

1. Use `AGENT_CONDA_ENV` when it is set.
2. Otherwise use `CONDA_DEFAULT_ENV` when it is set and not `base`.
3. Otherwise use a repository default only when one is explicitly declared in active agent instructions such as `AGENTS.md` or `.agents/rules/`.
4. If no environment can be resolved, ask the user before running Python, pytest, pre-commit, git-hook, or project-dependent commands.

Do not leave `<conda-env>` literally in commands. Substitute the resolved environment name, for example `conda run -n my-project-env pytest tests`.

## Finish criteria

Before completing a code change, verify that naming conventions, sidus table
attrs, public wrappers, tests, and related documentation still agree.


