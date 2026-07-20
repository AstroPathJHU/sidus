# Product Context

## Why This Project Exists

`sidus` exists to make spatial-omics workflows more scalable and consistent
when working with multiple samples and modalities. Repository documentation
describes the package as a tool for spatial analysis of diverse spatial omics
datasets that may contain multiple data modalities and samples.

## Problems It Solves

- Spatial-omics projects often contain sample-level data in different modality
  formats. `sidus` provides modality-specific loaders and project-level loading
  orchestration.
- Multi-sample analysis requires consistent naming and metadata. `sidus`
  standardizes element names and stores additional table attributes in
  `AnnData.uns` so downstream tools can automate behavior.
- Spatial plotting and analysis need a clean interface for selecting matching
  tables, images, shapes, labels, and points. `sidus` provides element request,
  resolver, and handler abstractions for this.
- Large image and spatial transform operations require reusable utilities for
  image grids, SpatialData transforms, image readers, coordinate systems, and
  bounding boxes.

## Expected User Experience

Users should be able to:

- Install the package with standard Python packaging workflows.
- Organize project data according to the documented default data organization
  schema or override most path components when loading data.
- Load individual samples or multi-sample projects into `SpatialData`.
- Analyze table data and produce spatial, metric, scatter, and heatmap plots.
- Use examples and tutorials in the Sphinx documentation to learn workflows.

## Data Organization Expectations

The default data organization is inspired by SDSS-style formats and resembles
the BIDS model. Documentation states that most paths can be customized for
sample loading, but adherence to the default format becomes more important when
autoloading and analyzing multiple samples.

Input paths are treated literally when supplied. Full paths are emphasized in
the documentation and should override default references unless otherwise
noted.

## Documentation Experience

Documentation lives under `docs/` and uses Sphinx with AutoAPI, Napoleon,
intersphinx, `nbsphinx`, and the `pydata_sphinx_theme`. Example notebooks live
under `docs/pkg_examples_tutorials/` and include core loading/plotting examples,
spatial clustering, modality-focused tutorials for AstroPath, Visium, and
Xenium, and documentation examples.

## Contribution Expectations

The contributing guide asks contributors not to push directly to `main`, to use
branches and pull requests, and to ensure checks pass before merging. Formatting
and linting are checked with Black, Flake8, Pylint, and Ruff according to
repository configuration.