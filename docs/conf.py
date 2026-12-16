"""Configuration file for the Sphinx documentation builder."""

# pylint: disable=invalid-name, redefined-builtin
# -- Path setup --------------------------------------------------------------

import pathlib
import sys
from datetime import datetime
from importlib.metadata import metadata
from zoneinfo import ZoneInfo

pkg_name = "sidus"
github_url = "https://github.com/AstroPathJHU/sidus"
sys.path.insert(0, str(pathlib.Path().resolve()))  # For extensions
#
# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information
#
info = metadata(pkg_name)
project = info["name"]
author = info["author"]
tz = ZoneInfo("America/New_York")
copyright = f"{datetime.now(tz=tz):%Y}, {author}"
release = info["version"]
version = release.split("+")[0]
#
# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration
#
nitpicky = True
classes_to_ignore = [
    "datashader.reductions.Reduction",
    "matplotlib.typing.ColorType",
    "numpy.typing.NDArray",
    "Parameters",
    "bokeh.models.formatters.CustomJSTickFormatter",
]
nitpick_ignore = [("py:class", name) for name in classes_to_ignore]
nitpick_ignore_regex = [
    (r"py:.*", r".*\[.*\]"),
]
#
extensions = [
    "sphinx.ext.napoleon",
    "myst_nb",
    "autoapi.extension",
    "sphinx.ext.intersphinx",
    "sphinx.ext.autodoc",
    "sphinx_design",
    "sphinx.ext.autosectionlabel",
    "sphinx.ext.extlinks",
    "sphinx_copybutton",
    "_extens.force_interpd",
]
source_suffix = {".rst": "restructuredtext", ".ipynb": "myst-nb", ".myst": "myst-nb"}
templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
#
intersphinx_mapping = {
    "anndata": ("https://anndata.scverse.org/en/stable/", None),
    "astropathdb": ("https://docs.astropath.org/", None),
    "awkward": ("https://awkward-array.org/doc/main", None),
    "cycler": ("https://matplotlib.org/cycler/", None),
    "dask": ("https://docs.dask.org/en/stable", None),
    "datashader": ("https://datashader.org", None),
    "geopandas": ("https://geopandas.org/en/stable", None),
    "holoviews": ("https://holoviews.org/", None),
    "matplotlib": ("https://matplotlib.org/stable", None),
    "nibabel": ("https://nipy.org/nibabel/", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "packaging": ("https://packaging.pypa.io/en/stable", None),
    "pandas": ("http://pandas.pydata.org/pandas-docs/dev", None),
    "panel": ("https://panel.holoviz.org/", None),
    "param": ("https://param.holoviz.org/en/docs/latest", None),
    "pyarrow": ("https://arrow.apache.org/docs", None),
    "pydantic": ("https://pydantic.dev/docs/validation/latest", None),
    "python": ("https://docs.python.org/3", None),
    "scanpy": ("https://scanpy.readthedocs.io/en/stable", None),
    "scipy": ("https://docs.scipy.org/doc/scipy", None),
    "shapely": ("https://shapely.readthedocs.io/en/latest/", None),
    "sqlalchemy": ("https://docs.sqlalchemy.org/en/20", None),
    "spatialdata": ("https://spatialdata.scverse.org/en/stable", None),
    "spatialdata_io": (
        "https://spatialdata.scverse.org/projects/io/en/stable",
        None,
    ),
    "torch": ("https://docs.pytorch.org/docs/stable", None),
    "xarray": ("https://docs.xarray.dev/en/stable", None),
    "zarr": ("https://zarr.readthedocs.io/en/stable/", None),
}
#
# -- Options for HTML output ---------------------------
#
html_theme = "shibuya"
html_title = project
html_static_path = ["_static"]
html_css_files = ["observatory.css"]
#
# Shibuya builds the copy-page button's URL and the canonical links from this.
html_baseurl = "https://astropathjhu.github.io/sidus/"
#
html_favicon = f"./_static/brand/{pkg_name}_favicon.svg"
#
html_last_updated_fmt = ""
#
# Shibuya builds its "Edit this page" and repository links out of these keys.
html_context = {
    "source_type": "github",
    "source_user": "AstroPathJHU",
    "source_repo": pkg_name,
    "source_version": "main",
    "source_docs_path": "/docs/",
}
#
# The theme's default right sidebar also carries two advertisement slots.
html_sidebars = {
    "**": [
        "sidebars/copy-page.html",
        "sidebars/localtoc.html",
        "sidebars/repo-stats.html",
        "sidebars/edit-this-page.html",
    ]
}
#
html_theme_options = {
    "light_logo": f"_static/brand/{pkg_name}_lockup_light.svg",
    "dark_logo": f"_static/brand/{pkg_name}_lockup_dark.svg",
    "accent_color": "blue",
    "color_mode": "auto",
    "github_url": github_url,
    "globaltoc_expand_depth": 0,
    "toctree_maxdepth": 5,
    "nav_links": [
        {"title": "Getting Started", "url": "getting_started/index"},
        {"title": "User Guide", "url": "user_guide/index"},
        {"title": "Concepts & Methods", "url": "concepts/index"},
        {"title": "Tutorials", "url": "tutorials/index"},
        {"title": "API Reference", "url": "_generated/index"},
        {"title": "Development", "url": "development/index"},
    ],
}
#
autosummary_generate = False  # sphinx.ext.autosummary
#
# -- Options for myst-nb -----------------------------------------------------
#
myst_enable_extensions = ["colon_fence", "deflist"]
nb_execution_mode = "off"
nb_scroll_outputs = True
# linkcheck ranks only text types; let it render the outputs stored as html or javascript alone
nb_mime_priority_overrides = [
    ("linkcheck", "text/html", 40),
    ("linkcheck", "application/javascript", 50),
]
suppress_warnings = ["mystnb.unknown_mime_type", "mystnb.exec"]
#
# -- Options for autosectionlabel --------------------------------------------
#
autosectionlabel_prefix_document = True
autosectionlabel_maxdepth = 1
#
# -- Options for the start ---------------------------------------------------
#
napoleon_use_admonition_for_examples = True
napoleon_preprocess_types = True
#
autodoc_typehints = "description"
autodoc_typehints_description_target = "all"
#
python_use_unqualified_type_names = True
add_module_names = False
#
# -- Options for autoapi -----------------------------------------------------
#
autoapi_root = "_generated"
autoapi_dirs = [pathlib.Path(f"../src/{pkg_name}")]
autoapi_own_page_level = "function"
autoapi_keep_files = False
autoapi_options = [
    "members",
    "inherited-members",
    "show-inheritance",
    "private-members",
    "undoc-members",
]
autoapi_generate_api_docs = True
autoapi_add_toctree_entry = True
autoapi_template_dir = pathlib.Path("./_templates").resolve()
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
