"""
Create docstrings for inherited classes kwargs

Logic is from matplotlib\\:
https://github.com/matplotlib/matplotlib/blob/main/lib/matplotlib/_docstring.py
"""

# pylint: disable=import-outside-toplevel
# pylint: disable=super-init-not-called

from collections import OrderedDict
from dataclasses import InitVar
import inspect
from importlib import import_module
from pathlib import Path
import pkgutil
from types import GetSetDescriptorType, MemberDescriptorType
from typing import MethodDescriptorType, MethodWrapperType
import re


import nbformat as nbf
from sphinx.util.typing import stringify_annotation
from sphinx.util import logging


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


def _get_type_annotations(obj) -> dict:
    """
    Gets the type annotations for an object.
    """
    # return getattr(obj, "__annotations__", {}) or getattr(
    #    obj.__init__, "__annotations__", {}
    # )
    annotations = {}
    if inspect.getattr_static(obj, "__init__", None) is not None:
        annotations = getattr(obj.__init__, "__annotations__", {}).copy()
    annotations.update(getattr(obj, "__annotations__", {}).copy())
    return annotations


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
        "sidus.tools.apply_transforms.ApplyTransforms",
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


def _validate_doc_obj(obj, name, cls=None):
    """
    Check if the object is a valid type for docstring processing

    Returns the fully qualified name and object if valid,
    otherwise returns the name and None.
    """
    if cls is None:
        key = f"{obj.__module__}.{obj.__qualname__}"
    else:
        key = f"{cls.__module__}.{cls.__qualname__}.{name}"
    # skip if it's a non-writable type, has no docstring, is a docstring itself,
    # is an inherited method, or is a dunder method
    if (
        isinstance(obj, NON_WRITABLE_TYPES)
        or obj.__doc__ is None
        or "doc" in getattr(obj, "__name__", "")
        or (name.startswith("__") and name.endswith("__"))
    ):
        return key, None
    return key, obj


def get_package_index(pkg):
    """
    Get all modules, classes, methods, and functions in a package.
    """
    pkg_modules = OrderedDict()
    pkg_classes = OrderedDict()
    pkg_methods = OrderedDict()
    pkg_functions = OrderedDict()
    #
    for module_info in pkgutil.walk_packages(pkg.__path__, pkg.__name__ + "."):
        #
        pkg_modules[module_info.name] = module_info
        #
        mod = import_module(module_info.name)
        #
        for name, _obj in inspect.getmembers(mod, inspect.isclass):
            class_mod = getattr(_obj, "__module__", "")
            #
            if not (
                class_mod == pkg.__name__
                or class_mod.startswith(pkg.__name__ + ".")
            ):
                continue
            #
            key, obj = _validate_doc_obj(_obj, name)
            pkg_classes[key] = obj

        #
        for name, obj in inspect.getmembers(mod, inspect.isfunction):
            func_mod = getattr(obj, "__module__", "")
            if not (
                func_mod == pkg.__name__
                or func_mod.startswith(pkg.__name__ + ".")
            ):
                continue
            key, obj = _validate_doc_obj(obj, name)
            pkg_functions[key] = obj
    #
    for cls in pkg_classes.values():
        if cls is None:
            continue
        for name, obj in inspect.getmembers(cls):
            if not (inspect.isfunction(obj) or inspect.ismethod(obj)):
                continue
            key, obj = _validate_doc_obj(obj, name, cls)
            pkg_methods[key] = obj
    #
    return pkg_modules, pkg_classes, pkg_functions, pkg_methods


def _docs_logger(
    msg, _type="warning", what=None, name=None, obj=None, raise_exception=False
):
    """Get a logger for the docs."""

    # we don't want to import the sidus logger to avoid circular imports
    # but we need to log things for docstrings, so we will use the root
    # logger and set the level to INFO, this way we can use the logger without
    # worrying about circular imports and we can still see the logs if needed

    logger = logging.getLogger(__name__)
    prefix = "[SIDUS DOCS]:"
    #
    qualname = getattr(obj, "__qualname__", None)
    obj = qualname if qualname else obj
    #
    additional_info = []
    for n, val in zip(["what", "name", "obj"], [what, name, obj]):
        if val is not None:
            additional_info.append(f"{n}={str(val)}")
    #
    if additional_info:
        msg = msg + " " + ", ".join(additional_info)
    #
    if _type.lower() == "info":
        logger.info("%s %s", prefix, msg)
    elif _type.lower() == "warning":
        logger.warning("%s %s", prefix, msg)
    elif _type.lower() == "error":
        logger.error("%s %s", prefix, msg)
        if raise_exception:
            raise ValueError(msg)
    else:
        logger.error(
            "%s Invalid log type: %s - message: %s", prefix, _type, msg
        )
        raise ValueError(f"Invalid log type: {_type}")


# pylint: disable=unused-argument
def sphinx_elements_to_skip(app, what, name, obj, skip, options):
    """
    Skip private and inherited elements from the docs autoapi.
    """
    #
    if what == "package" and (
        any(module in name for module in MODULES_TO_SKIP)
    ):
        _docs_logger(f"Skipping module {name}", "info", what, name, obj)
        return True
    if what in INHERITED_ELEMENTS_TO_SKIP and obj.inherited:
        if "._" in name or name.endswith("with_traceback"):
            return True
    return skip


def update_arg_line(annotations, line_content, arg_name, kwds):
    """
    For the first line of an argument add typing definitions and format.
    """
    line_content = line_content[len(f"{arg_name}:") :]
    #
    if arg_name in annotations:
        #
        arg_type = annotations[arg_name]
        #
        if isinstance(arg_type, InitVar):
            arg_type = arg_type.type
        #
        if isinstance(arg_type, str):
            typestring = arg_type
        else:
            typestring = stringify_annotation(arg_type, "smart")
        #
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
                _docs_logger(
                    f"Adding raw_mimetype to {ipath} cell {cellid}", "info"
                )
                metadata["raw_mimetype"] = "text/restructuredtext"
                edited = True

        if edited:
            nbf.write(ntbk, ipath)
