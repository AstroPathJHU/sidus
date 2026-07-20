# Project Brief

## Project Identity

`sidus` is the **Scalable Interface for Data and Universal Spatial-Omics**. It is
a Python package for spatial data visualization and analysis, maintained in the
`AstroPathJHU/sidus` repository.

## Core Purpose

The package supports analysis workflows for diverse spatial omics datasets that
span multiple samples and data modalities. The library is built around
`SpatialData` and `AnnData` objects and extends SpatialData readers and data
structures to improve scalability across sample collections.

## Primary Requirements

- Load and organize spatial-omics datasets into `SpatialData` containers.
- Support modality-driven loading for `visium`, `astropath`, and `xenium` data.
- Preserve standardized sample, element, table, and metadata conventions so
  downstream analysis and plotting can infer behavior consistently.
- Provide tools for resolving, querying, transforming, and handling SpatialData
  elements and annotated tables.
- Provide plotting interfaces for spatial elements, metrics, scatter plots, and
  heatmaps.
- Provide analysis utilities for table-based metrics such as scoring and
  counting variable sets.
- Maintain Sphinx and AutoAPI documentation, including example notebooks.

## Repository Scope

Main package source lives under `src/sidus/` and is organized into these core
areas:

- `sidus.io`: path models, image/transform readers, modality loaders, and
  project loading.
- `sidus.tools`: element resolution, handlers, transforms, color utilities,
  spatial geometry helpers, image grids, and synthetic data utilities.
- `sidus.plotting`: Holoviews/Panel and Matplotlib-oriented plotting entry
  points and renderers.
- `sidus.analysis`: table analysis functions and class-backed public wrappers.
- `sidus.externals`: external analysis or preprocessing wrappers such as Scanpy
  pipelines.
- `sidus.preprocessing`: preprocessing utilities such as MIF normalization.
- `sidus.shared`: constants, docs utilities, type definitions, SpatialData patch
  behavior, and shared helper functions.
- `sidus.logging`: project logging, warnings, and exceptions.

## Success Criteria for Future Work

Future changes should preserve:

- SpatialData/AnnData compatibility.
- Existing sample and element naming conventions.
- Sidus table metadata in `AnnData.uns`.
- Public wrapper patterns where module functions delegate to implementation
  classes.
- Compatibility with the test suite under `tests/` and documentation generation
  under `docs/`.

## Constraints and Non-Goals

- Do not remove or make optional the import of `sidus.shared._spatialdata_patch`
  from `src/sidus/__init__.py` unless the package design intentionally changes.
- Avoid introducing parallel lookup or resolver logic when existing helpers such
  as `sidus_element_label()` and `resolve_elements()` apply.
- Treat drift in loader-populated table metadata as a breaking change.
- Prefer evidence from repository files over assumptions when updating this
  Memory Bank.