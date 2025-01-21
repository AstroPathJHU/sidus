# pylint: skip-file
# Configuration file for the Sphinx documentation builder.

# -- Path setup --------------------------------------------------------------

import pathlib
import os
import sys
from datetime import datetime
from importlib.metadata import metadata

sys.path.insert(
    0, os.path.abspath("../src/sidus")
)  # Source code dir relative to this file
sys.path.insert(0, os.path.abspath("."))  # For extensions

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information
# from: https://github.com/scverse/spatialdata-plot/blob/main/docs/conf.py

info = metadata("sidus")
project = info["Name"]
author = info["Author"]
copyright = f"{datetime.now():%Y}, {author}"
version = info["Version"]
release = info["Version"]

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

nitpicky = True
nitpick_ignore = [
    ("py:class", "anndata._core.aligned_mapping.AxisArrays"),
    ("py:class", "anndata._core.aligned_mapping.AxisArraysView"),
    ("py:class", "Annotated[int, ResolutionRange()]"),
    ("py:class", "datashader.reductions.Reduction"),
    ("py:class", "dataclasses.InitVar"),
    ("py:class", "numpy.random.RandomState"),
    ("py:class", "datatree.DataTree"),
    ("py:class", "pandas.core.frame.DataFrame"),
]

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
    # "sphinxcontrib.plantuml",
]
autosummary_generate = False  # sphinx.ext.autosummary

templates_path = ["_templates"]
exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
]
#
intersphinx_mapping = dict(
    # numpy=("https://numpy.org/devdocs/", None),
    astropathdb=(
        "https://laughing-adventure-mzoz3p7.pages.github.io",
        "./_extens/astropath_objects.inv",
    ),
    anndata=("https://anndata.readthedocs.io/en/stable", None),
    datashader=("https://datashader.org", None),
    geopandas=("https://geopandas.org/en/stable", None),
    matplotlib=("https://matplotlib.org/stable", None),
    pandas=("http://pandas.pydata.org/pandas-docs/dev", None),
    python=("https://docs.python.org/3", None),
    sqlalchemy=("https://docs.sqlalchemy.org/en/20", None),
    spatialdata=("https://spatialdata.scverse.org/en/stable", None),
    spatialdata_io=(
        "https://spatialdata.scverse.org/projects/io/en/stable",
        None,
    ),
    xarray=("https://docs.xarray.dev/en/stable", None),
)
#
# -- Options for HTML output ---------------------------

html_theme = "pydata_sphinx_theme"
html_title = project
html_static_path = ["_static"]
html_logo = "./_figs/sidus_logo_only.svg"
html_favicon = "./_figs/sidus_logo.ico"

html_theme_options = {
    "header_links_before_dropdown": 4,
    "navigation_with_keys": False,
    "navigation_depth": 6,
}

html_css_files = [
    "custom.css",
]


# html_baseurl = ''

# autodoc
python_use_unqualified_type_names = True
# autodoc_typehints_description_target = "documented_params"
# autodoc_class_signature = "separated"
napoleon_preprocess_types = True
autodoc_typehints = "description"
autodoc_preserve_defaults = False
# autodoc_preserve_defaults = False
#
# sphinx_autodoc_typehints
# always_document_param_types = True
# always_use_bars_union = True
# typehints_document_rtype = False
# typehints_defaults = "comma"
# simplify_optional_unions = True
# typehints_use_signature = False
#
# autoapi
autoapi_root = str("_generated")
autoapi_dirs = [pathlib.Path("../src/sidus")]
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
    "anndata": ("https://anndata.readthedocs.io/en/stable/%s", "anndata%s"),
    "scripy": ("https://scirpy.scverse.org/en/stable/%s", "scripy%s"),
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
    "conda": (
        "".join(
            (
                "https://conda.io/projects/conda/en/latest/",
                "user-guide/install/index.html%s",
            )
        ),
        "install ``conda``%s",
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
