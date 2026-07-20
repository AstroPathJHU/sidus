# Active Context

## Current Work Focus

The current task is the initial creation of the Memory Bank for this repository.
No package code changes are being made for this task; the deliverable is a set
of repository-context Markdown files under `.agents/memory-bank/`.

## Recently Observed Repository Facts

- Existing `.agents/` content included `rules/` and `skills/`, but no
  `.agents/memory-bank/` directory was present before this task.
- The package is named `sidus` in `pyproject.toml` and described as
  "Scalable Interface for Data and Universal Spatial-Omics".
- Runtime dependencies include major spatial/scientific and visualization
  libraries such as `spatialdata`, `spatialdata_io`, `scanpy`, `shapely`,
  `geoviews`, `holoviews`, `bokeh`, `torch`, `awkward`, `opencv-python`, and
  `nibabel`.
- Optional dependency groups include `docs`, `r`, `test`, `jupyter`, and `dev`.
- Tests are configured with strict warning behavior via `pytest.ini_options` in
  `pyproject.toml`.
- Formatting and linting tools include Black, Flake8, Pylint, and Ruff.

## Active Implementation Rules

- Follow global `.clinerules` and repository `Agents.md` instructions.
- For Python commands, resolve the conda environment first; if no environment
  can be resolved, ask before running Python, pytest, pre-commit, or similar
  project-dependent commands.
- Use targeted, one-file-at-a-time edits.
- Preserve project conventions around `SpatialData`, `AnnData`, Sidus table
  attrs, sample/element naming, and public wrapper patterns.

## Important Project Patterns to Remember

- `src/sidus/__init__.py` intentionally imports
  `sidus.shared._spatialdata_patch` before importing package submodules.
- Project loading is orchestrated by `LoadProject` and the public
  `load_project()` wrapper in `src/sidus/io/sidus_io.py`.
- Modality loaders are mapped by `LOADERS_MAPPING` for `astropath`, `visium`,
  and `xenium`, with accepted kwargs constrained by
  `LOADERS_ALLOWED_KWARGS`.
- Public module functions should remain thin wrappers around class
  implementations where that pattern already exists.
- Use `sidus_element_label()` and `resolve_elements()` rather than creating
  parallel lookup behavior.
- Loaders must keep Sidus table attrs synchronized because handlers and
  downstream code infer behavior from them.

## Recent Changes

- Created `.agents/memory-bank/`.
- Added `projectbrief.md`.
- Added `productContext.md`.
- Added this `activeContext.md`.

## Immediate Next Steps

1. Create `systemPatterns.md`.
2. Create `techContext.md`.
3. Create `progress.md` with verification notes.
4. Verify the final file list and git status.

## Open Questions

- No open questions are currently blocking Memory Bank creation.
- The repository docs README badge advertises Python 3.11, 3.12, and 3.13,
  while `pyproject.toml` currently requires `>=3.12, <3.14`. Prefer
  `pyproject.toml` as the packaging source of truth unless the user asks to
  reconcile this discrepancy.