# pylint: skip-file
# Configuration file for the Sphinx documentation builder.

# -- Path setup --------------------------------------------------------------

import os
import pathlib
import sys
from datetime import datetime
from importlib.metadata import metadata

pkg_name = "sidus"
github_url = "https://github.com/AstroPathJHU/sidus"
#
sys.path.insert(
    0, os.path.abspath(f"../src/{pkg_name}")
)  # Source code dir relative to this file
sys.path.insert(0, os.path.abspath("."))  # For extensions
#
# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information
#
info = metadata(pkg_name)
project = info["name"]
author = info["author"]
copyright = f"{datetime.now():%Y}, {author}"
release = info["version"]
version = release.split("+")[0]
#
# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration
#
nitpicky = True
nitpick_ignore = [
    ("py:class", "datashader.reductions.Reduction"),
    ("py:class", "dataclasses.InitVar"),
    ("py:class", "numpy.random.RandomState"),
    ("py:class", "pandas.core.frame.DataFrame"),
    ("py:class", "pandas.core.series.Series"),
    ("py:class", "Parameterized"),
    ("py:class", "Parameters"),
    (
        "py:class",
        "spatialdata.transformations.ngff.ngff_transformations.NgffAffine",
    ),
    (
        "py:class",
        "spatialdata.transformations.ngff.ngff_transformations."
        "NgffBaseTransformation",
    ),
    (
        "py:class",
        "spatialdata.transformations.ngff.ngff_coordinate_system."
        "NgffCoordinateSystem",
    ),
    (
        "py:func",
        "spatialdata_io._get_tables_and_circles",
    ),
    ("py:class", "Ellipsis"),
    ("py:class", "awkward.highlevel.Array"),
    ("py:class", "numpy.typing.NDArray"),
]
#
extensions = [
    "sphinx.ext.napoleon",
    "nbsphinx",
    "autoapi.extension",
    "sphinx.ext.intersphinx",
    "sphinx.ext.autodoc",
    "_extens.force_interpd",
    "sphinx_design",
    "sphinx.ext.autosectionlabel",
    "sphinx.ext.extlinks",
    "sphinx.ext.todo",
]
autosummary_generate = False  # sphinx.ext.autosummary
templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
#
intersphinx_mapping = dict(
    anndata=("https://anndata.readthedocs.io/en/stable", None),
    astropathdb=(
        "https://laughing-adventure-mzoz3p7.pages.github.io",
        "./_extens/astropath_objects.inv",
    ),
    awkward=("https://awkward-array.org/doc/main", None),
    dask=("https://docs.dask.org/en/stable", None),
    datashader=("https://datashader.org", None),
    geopandas=("https://geopandas.org/en/stable", None),
    matplotlib=("https://matplotlib.org/stable", None),
    numpy=("https://numpy.org/doc/stable/", None),
    packaging=("https://packaging.pypa.io/en/stable", None),
    pandas=("http://pandas.pydata.org/pandas-docs/dev", None),
    param=("https://param.holoviz.org/en/docs/latest", None),
    python=("https://docs.python.org/3", None),
    scanpy=("https://scanpy.readthedocs.io/en/stable", None),
    scipy=("https://docs.scipy.org/doc/scipy", None),
    sqlalchemy=("https://docs.sqlalchemy.org/en/20", None),
    spatialdata=("https://spatialdata.scverse.org/en/stable", None),
    spatialdata_io=(
        "https://spatialdata.scverse.org/projects/io/en/stable",
        None,
    ),
    torch=("https://docs.pytorch.org/docs/stable", None),
    xarray=("https://docs.xarray.dev/en/stable", None),
)
#
# -- Options for HTML output ---------------------------
#
html_theme = "pydata_sphinx_theme"
html_title = project
html_static_path = ["_static"]
html_css_files = ["custom.css"]
#
html_logo = f"./_figs/{pkg_name}_logo.svg"
html_favicon = f"./_figs/{pkg_name}_favicon.ico"
#
html_context = {"default_mode": "auto"}
html_last_updated_fmt = ""
#
html_theme_options = {
    "header_links_before_dropdown": 4,
    "navigation_with_keys": False,
    "navigation_depth": 6,
    "footer_start": ["copyright"],
    "footer_end": ["version", "last-updated"],
    "icon_links": [
        {
            "name": "GitHub",
            "url": github_url,
            "icon": "fa-brands fa-github",
            "type": "fontawesome",
        },
    ],
}
#
# -- Options for autosectionlabel --------------------------------------------
#
autosectionlabel_prefix_document = True
#
# -- Options for autodoc -----------------------------------------------------
#
python_use_unqualified_type_names = True
napoleon_preprocess_types = True
autodoc_typehints = "description"
autodoc_preserve_defaults = False
#
# -- Options for autoapi -----------------------------------------------------
#
autoapi_root = str("_generated")
autoapi_dirs = [pathlib.Path(f"../src/{pkg_name}")]
autoapi_own_page_level = "attribute"
autoapi_keep_files = False
autoapi_options = [
    "members",
    "inherited-members",
    "show-inheritance",
    "show-module-summary",
    "private-members",
]
autoapi_generate_api_docs = True
autoapi_add_toctree_entry = True
autoapi_template_dir = pathlib.Path(os.path.abspath("./_templates"))
#
# extlinks
# for use inside docstrings, links only in rst are
# added to ./defs/external_refs.txt
#
extlinks_detect_hardcoded_links = True
extlinks = {
    "spatialdata_io": (
        "https://spatialdata.scverse.org/projects/io/en/stable/%s",
        "spatialdata_io%s",
    ),
    "spaceranger": (
        "".join(
            (
                "https://support.10xgenomics.com/spatial-gene-expression",
                "/software/pipelines/latest/output/overview/%s",
            )
        ),
        "Space Ranger Output%s",
    ),
}
#
# plantuml
# expects plantuml.jar in _extens folder
# won't be loaded to github.
#
# plantuml_jar = f"{os.path.abspath('.')}/_extens/plantuml.jar"
# plantuml = f"java -jar {plantuml_jar}"
# plantuml_output_format = "svg"
