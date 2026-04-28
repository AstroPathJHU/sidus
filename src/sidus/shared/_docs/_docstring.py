"""
Create docstrings for inherited classes kwargs

Logic is from matplotlib\\:
https://github.com/matplotlib/matplotlib/blob/main/lib/matplotlib/_docstring.py
"""

# pylint: disable=import-outside-toplevel
# pylint: disable=super-init-not-called

import inspect
from importlib import import_module
from pathlib import Path
import pkgutil
from types import GetSetDescriptorType, MemberDescriptorType
from typing import MethodDescriptorType, MethodWrapperType
import re

import nbformat as nbf
from sphinx.util.typing import stringify_annotation


def recursive_subclasses(cls):
    """
    Yield *cls* and direct and indirect subclasses of *cls*.

    Added directly to remove dep. on ``matplotlib``
    version with this function.
    # from matplotlib._api import recursive_subclasses
    """
    yield cls
    for subcls in cls.__subclasses__():
        yield from recursive_subclasses(subcls)


def _get_type_annotations(obj):
    """
    Gets the type annotations for an object.

    """
    return getattr(obj, "__annotations__", {}) or getattr(
        obj.__init__, "__annotations__", {}
    )


class _KwdocLoader(dict):
    """
    Used to get the documentation for the keyword arguments.

    Will also remove the ``**kwargs`` argument.
    """

    _base_class_ids = []
    types = {}

    def __missing__(self, key):
        #
        obj = self._get_key_target(key)
        self.types.setdefault(key, _get_type_annotations(obj))
        return self.setdefault(key, self.extract_kwdoc_for_kwargs(obj))

    def _get_key_id(self, key):
        if not key.endswith(":args"):
            raise KeyError(key)
        name = key[: -len(":args")]
        name = name.strip()

        if "." in name:
            return name.split(".")
        return name, None

    def _get_class_elements(self):
        for class_id in self._base_class_ids:
            mod_name, class_name = class_id.rsplit(".", 1)
            class_ = getattr(import_module(mod_name), class_name)
            yield from recursive_subclasses(class_)

    def _get_key_target(self, key):
        """
        Basic parser to lookup the substitution.

        The lookup is for elements before ":args", by default
        this looks up class docstrings but can also be used to lookup
        method docstrings.

        The class with the source documentation should inherit from the
        parent defined in the `_Kwdocloaders` of the ``_docstring.interpd``
        decorateor applied. (Ex. `PathUtils` for the basic decorator,
        `VizBase` for the `interpd_viz`, etc.)
        """
        name, meth = self._get_key_id(key)
        class_elements = self._get_class_elements()
        #
        try:
            obj = next(obj for obj in class_elements if obj.__name__ == name)
        except StopIteration as e:
            raise KeyError(key) from e
        except ValueError as e:
            raise KeyError(key) from e
        if meth is not None:
            return getattr(obj, meth)
        return obj

    def extract_kwdoc_for_kwargs(self, obj):
        """Extract only the kwargs-related section from the docstring."""
        doc = obj.__doc__
        if doc is None:
            return ""

        # Clean and split the docstring into lines
        lines = inspect.cleandoc(doc).splitlines()
        # Find the "Args:" section and only keep the part related to kwargs
        is_args_section = False
        in_kwargs_section = False
        filtered_lines = []

        for line in lines:
            #
            if "Args:" in line:
                is_args_section = True
                continue
            #
            if not is_args_section:
                continue
            #
            if line == "":  # empty line indicates end of args
                break
            #
            if line.strip().startswith("**kwargs:"):
                in_kwargs_section = True
                continue
            #
            indent = len(line) - len(line.lstrip())
            #
            if in_kwargs_section:
                if indent == 4:  # indent 4 indicates a new parameter
                    in_kwargs_section = False
                else:
                    continue
            #
            filtered_lines.append(line)

        return ("\n".join(filtered_lines)).lstrip()


class _PathsKwdocLoader(_KwdocLoader):
    _base_class_ids = [
        "sidus.tools.sdata_utils._accessors.ElementHandler",
        "sidus.io._utils.PathUtils",
        "sidus.plotting.viz_base.VizBase",
        "sidus.plotting.hv_base.HVSDataPlotBase",
        "sidus.tools.apply_transforms.ApplyTransformsBase",
    ]


SUB_PATH_IO_NOTE = """
.. note::

    Always provide fully qualified paths when providing path arguments.
    Paths downstream of provided arguments will be referenced from the
    provided argument in the :ref:`data_structure_diagram_doc` but paths
    upstream will remain unchanged. The exception are *paths* that exist
    as properties but not arguments (most of the :spaceranger:`\\ ` files),
    only file names should be provided.

.. seealso::

    :ref:`data_structure_diagram_doc`:
        - Diagram of the directory structure with path delination and
          descriptions.

    :spaceranger:`\\ `:
        - Description of the :spaceranger:`\\ ` output.

    :ref:`examples`:
        - For examples on how to load the data with our default
          readers.
"""

ON_PROJECT = """on_project: Perform only on the :term:`merged_key` of the
:term:`datatype_key` group."""
ON_SAMPLES = """on_samples: Perform only on the separate sample tables defined
by having the same :term:`datatype_key`."""
ELEMENT_SAMPLEID = """sampleid: A specific sampleid to use. This will be used
to find elements as a prefix with or without a prepending "sampleid\\_"."""
ELEMENT_COORDINATE_SYSTEM = """coordinate_system: The coordinate system to use,
elements are first filtered by the coordinate system if provided. If None,
elements are returned regardless of coordinate system."""
ELEMENT_IMAGES_ID = """images_element_id: The "images" element label or label
suffix to use."""
ELEMENT_LABELS_ID = """labels_element_id: The "labels" element label or label
suffix to use."""
ELEMENT_SHAPES_ID = """shapes_element_id: The "shapes" element label or label
suffix to use."""
ELEMENT_POINTS_ID = """points_element_id: The "points" element label or label
suffix to use."""
ELEMENT_TABLE_NAME = """table_name: The "tables" element label or label
suffix to use."""
ELEMENT_COLUMN = """column: The column name in the table to search for. The
column is expected to be in the "tables" selected if provided."""
ELEMENT_VAR_COLUMN = """var_column: The var column name in the table to search
for. This is a column in the var `AnnData` property of the table, when
provided the column parameter should specify the indexes of the var table in
the `var_column`. If provided this column must be present the var table."""
ELEMENT_GROUPS = """groups: A mapping (or list of mappings) of group names to
values to search for in the table. Each mapping should be of the form
``{group_name: group_value}`` where group_value is used to filter the
table for the specified group_name. The group_name should be a
column in the table specified by the column parameter. If multiple
groups are provided, they will be combined with an AND operation."""
ANNOTATED_ELEMENT_COLUMN = """column: The column name in the table to search
for. The column is expected to be in the "tables" selected. Can also be a list
or mapping (or list of) of columns to dictionaries specifying kwargs
for the table search."""
SET_TABLE_ANNO_TARGET = """set_table_annotation_target: If True, set the
annotation target of the table according to the SpatialData specification
for tables annotating a SpatialElement."""


class _KwdocSubstitution:
    """
    A `.Substitution` from ``matplotlib``, also includes type annotations.

    Was specifically designed for argument documentation, but additional
    subsitutions can be added by passing a named substitution to the
    ``params`` dictionary.

    The substitution is formatted as %(classname:args)s in the
    target docstring. The lookup is for elements before ":args",
    by default this looks up class docstrings but can also be used to lookup
    method docstrings.

    The class with the source documentation should inherit either
    ``SciBase`` or ``VizBase``. The target just needs the substitution
    reference and ``_docstring.interpd`` decorator.
    """

    def __init__(self, default_loader=_PathsKwdocLoader()):
        self.params = default_loader
        self.params["path_io_note"] = SUB_PATH_IO_NOTE
        self.params["on_project"] = ON_PROJECT
        self.params["on_samples"] = ON_SAMPLES
        self.params["element_sampleid"] = ELEMENT_SAMPLEID
        self.params["element_coordinate_system"] = ELEMENT_COORDINATE_SYSTEM
        self.params["element_images_id"] = ELEMENT_IMAGES_ID
        self.params["element_labels_id"] = ELEMENT_LABELS_ID
        self.params["element_shapes_id"] = ELEMENT_SHAPES_ID
        self.params["element_points_id"] = ELEMENT_POINTS_ID
        self.params["element_table_name"] = ELEMENT_TABLE_NAME
        self.params["element_column"] = ELEMENT_COLUMN
        self.params["element_var_column"] = ELEMENT_VAR_COLUMN
        self.params["element_groups"] = ELEMENT_GROUPS
        self.params["annotated_element_column"] = ANNOTATED_ELEMENT_COLUMN
        self.params["set_table_annotation_target"] = SET_TABLE_ANNO_TARGET

    def __call__(self, obj):
        #
        if not obj.__doc__:
            return obj
        #
        _docs = inspect.cleandoc(obj.__doc__)
        arg_substitutions = re.findall(r"%\(([^)]*?:args)\)s", _docs)
        obj.__doc__ = _docs % self.params
        #
        if not arg_substitutions:
            return obj
        #
        annotations = _get_type_annotations(obj)
        for key in arg_substitutions:
            annotations.update(self.params.types[key])
        obj.__annotations__ = annotations
        #
        return obj

    def update(self, *args, **kwargs):
        """
        Update ``self.params`` (which must be a dict) with the supplied args.
        """
        self.params.update(*args, **kwargs)


interpd = _KwdocSubstitution()


NON_WRITABLE_TYPES = (
    GetSetDescriptorType,
    MemberDescriptorType,
    MethodDescriptorType,
    MethodWrapperType,
)
MODULES_TO_SKIP = ["_docs", "_geoalchemy2_patch"]
INHERITED_ELEMENTS_TO_SKIP = ["attribute", "method", "data", "property"]


def get_modules_and_classes(pkg):
    """
    Get all modules and classes in a package.
    """

    modules = list(pkgutil.walk_packages(pkg.__path__, pkg.__name__ + "."))
    #
    pkg_classes = []
    #
    for module in modules:
        mod = import_module(module.name)
        classes = inspect.getmembers(mod, inspect.isclass)
        pkg_classes.extend(
            c for c in classes if c[1].__module__.startswith(pkg.__name__)
        )
    #
    return modules, pkg_classes


# pylint: disable=unused-argument
def sphinx_elements_to_skip(app, what, name, obj, skip, options):
    """
    Skip private and inherited elements from the docs autoapi.
    """
    if what == "package" and (
        any(module in name for module in MODULES_TO_SKIP)
    ):
        print(f"Skipping module {name}")
        return True
    if what in INHERITED_ELEMENTS_TO_SKIP and obj.inherited:
        if "._" in name or name.endswith("with_traceback"):
            return True
    return skip


def update_arg_line(obj, line_content, arg_name):
    """
    For the first line of an argument add typing definitions and format.
    """
    line_content = line_content[len(f"{arg_name}:") :]
    # type string
    annotations = {}
    if hasattr(obj, "__annotations__"):
        annotations = obj.__annotations__
    if (
        len(annotations) == 0
        and hasattr(obj, "__init__")
        and hasattr(obj.__init__, "__annotations__")
    ):
        annotations = obj.__init__.__annotations__
    #
    if arg_name in annotations:
        #
        arg_type = annotations[arg_name]
        #
        if not inspect.isclass(arg_type) and hasattr(arg_type, "type"):
            arg_type = arg_type.type
        #
        typestring = stringify_annotation(arg_type, "smart")
        typestring = f":type {arg_name}: {typestring}\n"
    else:
        typestring = ""
    #
    arg_name = arg_name.replace("*", "\\*")
    #
    return f"{typestring}:param {arg_name}:{line_content}"


def preprocess_notebooks(app):
    """Add raw_mimetype to raw cells in notebooks for myst_nb."""
    srcdir = Path(app.srcdir)
    notebooks = srcdir.rglob("*.ipynb")  # Recursively find notebooks

    for ipath in notebooks:
        ntbk = nbf.read(ipath, nbf.NO_CONVERT)
        edited = False

        for cell in ntbk.cells:
            if cell.get("cell_type") != "raw":
                continue
            metadata = cell.setdefault("metadata", {})
            if "raw_mimetype" not in metadata:
                cellid = cell.get("id", "<no-id>")
                print(f"Adding raw_mimetype to {ipath} cell {cellid}")
                metadata["raw_mimetype"] = "text/restructuredtext"
                edited = True

        if edited:
            nbf.write(ntbk, ipath)
