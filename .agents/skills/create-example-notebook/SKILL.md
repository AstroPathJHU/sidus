---
name: create-example-notebook
description: Write or update an example notebook for the package. Use this skill when creating or editing Jupyter notebooks under `docs/pkg_examples_tutorials`. These notebooks are documentation sources and are built by Sphinx with `nbsphinx` and the project notebook preprocessor.
---

# Skill: Create an example or tutorial notebook

Use this skill when creating or editing Jupyter notebooks under
`docs/pkg_examples_tutorials/`. These notebooks are documentation sources and
are built by Sphinx with `nbsphinx` and the project notebook preprocessor.

Notebook prose must use **raw cells**, not markdown cells. The raw cells should
contain valid reStructuredText (RST), because
`src/sidus/shared/_docs/_docstring.py::preprocess_notebooks` adds
`metadata.raw_mimetype = "text/restructuredtext"` to raw cells during the docs
build when it is missing.

Recommended raw-cell metadata:

```json
{
  "cell_type": "raw",
  "metadata": {
    "raw_mimetype": "text/restructuredtext",
    "vscode": {
      "languageId": "raw"
    }
  },
  "source": [
    "RST content goes here.\n"
  ]
}
```

## 1. For the first raw cell in a notebook

- Include reusable external reference definitions when the notebook uses them:

  ```rst
  .. include:: ../../defs/external_refs.txt
  ```

  Adjust the relative path if the notebook is moved deeper or shallower in
  `docs/pkg_examples_tutorials/`.
- Add a stable label that can be targeted from toctrees and references:

  ```rst
  .. _my_example_label:
  ```

- Add one top-level RST title with matching adornment length:

  ```rst
  ==========================
  My Example Notebook Title
  ==========================
  ```

## 2. Notebook structure checklist

- Put the notebook in the appropriate section directory:
  - `docs/pkg_examples_tutorials/core/` for core package workflows.
  - `docs/pkg_examples_tutorials/technology_focus/` for technology-specific
    workflows such as Visium, Xenium, or AstroPath.
  - `docs/pkg_examples_tutorials/spatial/` for spatial analysis workflows.
  - `docs/pkg_examples_tutorials/documentation/` for documentation-building
    examples.
- Add the notebook stem to the relevant hidden `.. toctree::` in
  `docs/pkg_examples_tutorials/examples_and_tutorials.rst`.
- Add or update a `.. grid-item-card::` in
  `docs/pkg_examples_tutorials/examples_and_tutorials.rst` when the notebook
  should appear on the examples landing page.
- Store supporting images under the sibling `imgs/` directory for that section
  and reference them with paths relative to the notebook or landing page.
- Use code cells only for executable Python examples. Keep explanatory prose in
  raw RST cells.

## 3. RST content checklist for raw cells

- Use Sphinx roles for code and domain references instead of plain text:

  ```rst
  :mod:`.io`
  :func:`.load_visium`
  :meth:`~.VisiumSample.load_visium`
  :class:`~spatialdata.SpatialData`
  :class:`~anndata.AnnData`
  :term:`sampleid`
  :term:`sample_path`
  :term:`spatial_rna`
  :term:`datatype_key`
  :ref:`data_organization_doc`
  ```

- Prefer substitutions from `docs/defs/external_refs.txt`, such as
  `|spaceranger|` and `|astropath|`, when writing narrative RST prose.
- Prefer intersphinx-compatible references for external APIs, such as
  `:func:`spatialdata_io.visium`` or `:func:`scanpy.tl.score_genes``.
- Use `:ref:` for links to labeled documentation pages and sections.
- Keep prose wrapped around 80 characters where practical.
- Use RST section adornments consistently. In notebooks, avoid skipping heading
  levels within a tutorial.
- Escape pluralized glossary terms when needed, for example
  ``:term:`sample`\\s`` in JSON notebook source.

## 4. Content of notebooks

- Ensure examples are easy to follow and have clear section headings.
- Notebooks for examples should help users learn how to use commands
  and should not be overwhelming to read.
- Assume users have some domain knowledge but are not experts.
- link to external resources for methods for code concepts that are specialized
  to that specific domain (e.g. `xarray` and `geopandas`).

## 5. Notebook quality checklist

- Confirm all prose cells are `"cell_type": "raw"` and contain RST, not
  markdown.
- Confirm raw cells either already have
  `"raw_mimetype": "text/restructuredtext"` or can be safely handled by
  `preprocess_notebooks` during docs generation.
- Confirm labels in notebooks match `:link:` targets and toctree entries in
  `examples_and_tutorials.rst`.
- Confirm code examples import from public APIs and use existing tutorial data
  conventions rather than one-off paths when possible.
- Confirm generated documentation will not contain unresolved substitutions,
  broken Sphinx roles, or raw URLs where reusable references exist.
