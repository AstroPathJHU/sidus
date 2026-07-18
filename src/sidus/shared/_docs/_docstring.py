r"""Create docstrings for inherited classes kwargs.

Substitution logic is from matplotlib\\:
https://github.com/matplotlib/matplotlib/blob/main/lib/matplotlib/_docstring.py
"""

import inspect
import pkgutil
import re
from collections import OrderedDict
from dataclasses import InitVar
from importlib import import_module
from pathlib import Path
from types import GetSetDescriptorType, MemberDescriptorType, ModuleType
from typing import Any, ClassVar, MethodDescriptorType, MethodWrapperType

import astroid.nodes
import nbformat as nbf
from autoapi import _astroid_utils
from autoapi.directives import AutoapiSummary
from docutils import nodes
from sphinx import addnodes
from sphinx.domains.python import PyAttribute, PyFunction, PyMethod
from sphinx.util import logging
from sphinx.util.console import colorize
from sphinx.util.docstrings import prepare_docstring
from sphinx.util.typing import restify

from sidus.shared._docs._substitutions import SUBSTITUTION_REFS

MODULES_TO_SKIP = ["_docs", "_geoalchemy2_patch", "_spatialdata_patch"]
INHERITED_ELEMENTS_TO_SKIP = ["attribute", "method", "data", "property"]
NAMES_TO_SKIP = [("property", "param")]
INDENT = 4
NON_WRITABLE_TYPES = (
    GetSetDescriptorType,
    MemberDescriptorType,
    MethodDescriptorType,
    MethodWrapperType,
)
SIDUS_BASE_CLASSES = [
    "sidus.io._utils.PathUtils",
    "sidus.tools.apply_transforms.ApplyTransforms",
    "sidus.tools.handlers._tables.TablesAnalyzer",
    "sidus.plotting.hv_base.HVSDataPlotBase",
]
TYPE_ALIASES = {
    "anndata._core.anndata.AnnData": "anndata.AnnData",
    "pandas.core.frame.DataFrame": "pandas.DataFrame",
    "pandas.core.series.Series": "pandas.Series",
    "awkward.highlevel.Array": "ak.Array",
}
RETURN_ANNOTATION = "return"
# pylint: disable=protected-access
_original_resolve_annotation = (
    _astroid_utils._resolve_annotation  # noqa: SLF001
)


def _resolve_annotation(annotation: astroid.nodes.NodeNG) -> str:
    """Resolve type annotation to string, handling Ellipsis."""
    if (
        isinstance(annotation, astroid.nodes.Const)
        and annotation.value is Ellipsis
    ):
        return "..."

    return _original_resolve_annotation(annotation)


class AutoapiSummaryNoSignature(AutoapiSummary):
    """AutoapiSummary directive that does not include signatures."""

    def get_items(self, names):
        items = super().get_items(names)

        return [
            (display_name, "", summary, real_name)
            for display_name, signature, summary, real_name in items
        ]


class LabeledPyFunction(PyFunction):
    """A PyFunction directive that adds a label to the signature."""

    def get_signature_prefix(self, sig: str) -> list[nodes.Node]:
        return [
            addnodes.desc_sig_keyword("", "function"),
            addnodes.desc_sig_space(),
            *super().get_signature_prefix(sig),
        ]


class LabeledPyAttribute(PyAttribute):
    """A PyAttribute directive that adds a label to the signature."""

    def get_signature_prefix(self, sig: str) -> list[nodes.Node]:
        return [
            addnodes.desc_sig_keyword("", "attribute"),
            addnodes.desc_sig_space(),
            *super().get_signature_prefix(sig),
        ]


class LabeledPyMethod(PyMethod):
    """A PyMethod directive that adds a label to the signature."""

    def get_signature_prefix(self, sig: str) -> list[nodes.Node]:
        prefix = list(super().get_signature_prefix(sig))

        special = {
            "abstract",
            "abstractmethod",
            "async",
            "classmethod",
            "final",
            "staticmethod",
        }

        if not special.intersection(self.options):
            prefix[:0] = [
                addnodes.desc_sig_keyword("", "method"),
                addnodes.desc_sig_space(),
            ]

        return prefix


def recursive_subclasses(cls):
    """Yield *cls* and direct and indirect subclasses of *cls*.

    Added directly to remove dep. on ``matplotlib``
    version with this function.
    # from matplotlib._api import recursive_subclasses
    """
    yield cls
    for subcls in cls.__subclasses__():
        yield from recursive_subclasses(subcls)


def get_type_annotations(obj) -> dict:
    """Gets the type annotations for an object."""
    annotations = {}
    if inspect.getattr_static(obj, "__init__", None) is not None:
        annotations = getattr(obj.__init__, "__annotations__", {}).copy()
    annotations.update(getattr(obj, "__annotations__", {}).copy())
    return annotations


class _KwdocLoader(dict):
    """Used to get the documentation for the keyword arguments.

    Will also remove the ``**kwargs`` argument.
    """

    _base_class_ids: ClassVar[list[str]] = []
    types: ClassVar[dict[str, type]] = {}

    def __missing__(self, key):
        #
        obj = self._get_key_target(key)
        self.types.setdefault(key, get_type_annotations(obj))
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
        """Basic parser to lookup the substitution.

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
        #
        for line in lines:
            #
            if "Args:" in line:
                is_args_section = True
                continue
            #
            if not is_args_section:
                continue
            #
            if not line.lstrip() and not len(
                line.lstrip()
            ):  # empty line indicates end of args
                break
            #
            if line.strip().startswith("**kwargs:"):
                in_kwargs_section = True
                continue
            #
            if in_kwargs_section:
                indent = len(line) - len(line.lstrip())
                if indent == INDENT:  # indent INDENT indicates a new parameter
                    in_kwargs_section = False
                else:
                    continue
            #
            filtered_lines.append(line)

        return ("\n".join(filtered_lines)).lstrip()


class _PathsKwdocLoader(_KwdocLoader):
    _base_class_ids: ClassVar[list[str]] = SIDUS_BASE_CLASSES


class _KwdocSubstitution:
    """A `.Substitution` from ``matplotlib``, also includes type annotations.

    Was specifically designed for argument documentation, but additional
    subsitutions can be added by passing a named substitution to the
    ``params`` dictionary.

    The substitution is formatted as %{classname:args}s in the
    target docstring. The lookup is for elements before ":args",
    by default this looks up class docstrings but can also be used to lookup
    method docstrings.

    The class with the source documentation should inherit either
    ``SciBase`` or ``VizBase``. The target just needs the substitution
    reference and ``_docstring.interpd`` decorator.
    """

    SUB_RE = re.compile(r"%\{(?P<key>[^}]+)\}s")
    _ARG_RE = re.compile(r"%\{(?P<key>[^}]+:args)\}s")

    def __init__(self, default_loader=_PathsKwdocLoader):
        self.params = default_loader()
        self.params.update(SUBSTITUTION_REFS)

    def __call__(self, obj):
        #
        if not obj.__doc__:
            return obj
        #
        _docs = inspect.cleandoc(obj.__doc__)
        arg_substitutions = re.findall(self._ARG_RE, _docs)
        obj.__doc__ = self.SUB_RE.sub(
            lambda match: self.params[match.group("key")], _docs
        )
        #
        if not arg_substitutions:
            return obj
        #
        annotations = get_type_annotations(obj)
        for key in arg_substitutions:
            annotations.update(self.params.types[key])
        #
        obj.__annotations__ = annotations
        #
        return obj

    def update(self, *args, **kwargs):
        """Update ``self.params`` (which must be a dict) with supplied args."""
        self.params.update(*args, **kwargs)


interpd = _KwdocSubstitution()


def docs_logger(
    msg,
    _type="warning",
    what=None,
    name=None,
    obj=None,
    *,
    raise_exception=False,
):
    """Get a logger for the docs."""
    # we don't want to import the sidus logger to avoid circular imports
    # but we need to log things for docstrings, so we will use the root
    # logger and set the level to INFO, this way we can use the logger without
    # worrying about circular imports and we can still see the logs if needed

    logger = logging.getLogger(__name__)
    prefix = colorize("bold", "[SIDUS DOCS] ")
    #
    qualname = getattr(obj, "__qualname__", None)
    obj = qualname or obj
    #
    additional_info = []
    for n, val in zip(["what", "name", "obj"], [what, name, obj], strict=True):
        if val is not None:
            additional_info.append(f"{n}={val!s}")
    #
    if additional_info:
        msg = msg + " " + ", ".join(additional_info)
    #
    if _type.lower() == "info":
        logger.info("%s %s", prefix, colorize("darkgreen", msg))
    elif _type.lower() == "warning":
        logger.warning("%s %s", prefix, colorize("darkred", msg))
    elif _type.lower() == "error":
        logger.error("%s %s", prefix, colorize("darkred", msg))
        if raise_exception:
            raise ValueError(msg)
    else:
        logger.error(
            "%s Invalid log type: %s - message: %s", prefix, _type, msg
        )
        msg = f"Invalid log type: {_type}"
        raise ValueError(msg)


def _get_fully_qualified_name(
    obj: Any, name: str, pkg: ModuleType, cls: type | None = None
) -> str | None:
    """Check if the object is a valid type for docstring processing."""
    if cls is None:
        mod = getattr(obj, "__module__", "")
        if not (mod == pkg.__name__ or mod.startswith(pkg.__name__ + ".")):
            return None
        key = f"{obj.__module__}.{obj.__qualname__}"
    else:
        if (
            not (inspect.isfunction(obj) or inspect.ismethod(obj))
            # or inspect.getattr_static(obj, "__self__", None) is not None
        ):
            return None
        key = f"{cls.__module__}.{cls.__qualname__}.{obj.__name__}"
    # skip if it's a non-writable type, has no docstring, is a docstring itself,
    # is an inherited method, or is a dunder method
    if (
        isinstance(obj, NON_WRITABLE_TYPES)
        or obj.__doc__ is None
        or "doc" in getattr(obj, "__name__", "")
        or (name.startswith("__") and name.endswith("__"))
    ):
        return None
    return key


def get_package_index(pkg) -> dict[str, dict[str, Any]]:
    """Get all modules, classes, methods, and functions in a package."""
    pkg_classes = OrderedDict()
    pkg_methods = OrderedDict()
    pkg_functions = OrderedDict()
    #
    for module_info in pkgutil.walk_packages(pkg.__path__, pkg.__name__ + "."):
        #
        mod = import_module(module_info.name)
        #
        for name, _obj in inspect.getmembers(mod, inspect.isclass):
            key = _get_fully_qualified_name(_obj, name, pkg)
            if key is None:
                continue
            pkg_classes[key] = _obj

        #
        for name, _obj in inspect.getmembers(mod, inspect.isfunction):
            key = _get_fully_qualified_name(_obj, name, pkg)
            if key is None:
                continue
            pkg_functions[key] = _obj
    #
    for cls in pkg_classes.values():
        if cls is None:
            continue
        for name, _obj in inspect.getmembers(cls):
            key = _get_fully_qualified_name(_obj, name, pkg, cls)
            if key is None:
                continue
            pkg_methods[key] = _obj
    #
    return {
        "class": pkg_classes,
        "function": pkg_functions,
        "method": pkg_methods,
    }


def _docstring_match_score(obj, target):
    """Score how well *obj*'s docstring matches incoming Sphinx lines."""
    candidate = prepare_docstring(getattr(obj, "__doc__", None) or "")
    if candidate == target:
        return len(candidate)
    if len(candidate) > len(target):
        return len(
            [line for line in candidate if line in target and line.strip()]
        )
    return len([line for line in target if line in candidate and line.strip()])


def find_object_to_process(
    pkg_index: dict[str, dict[str, Any]],
    what: str,
    name: str,
    lines: list[str],
):
    """Find a package object by fully qualified or short name."""
    if not any(re.findall(_KwdocSubstitution.SUB_RE, line) for line in lines):
        return False
    #
    if what not in pkg_index:
        return False
    #
    objects = pkg_index.get(what, {})
    if name in objects:
        matches = [(name, objects[name])]
    else:
        matches = [
            (qualname, obj)
            for qualname, obj in objects.items()
            if qualname.endswith("." + name)
        ]
    #
    if len(matches) == 0:
        return False
    #
    if len(matches) == 1:
        return matches[0][1]
    #
    if what != "method":
        msg = (
            f"Ambiguous {what} {name!r}; found: "
            f"{', '.join(qualname for qualname, _ in matches)}"
        )
        raise ValueError(msg)
    #
    target = prepare_docstring("\n".join(lines or []))
    scored = [
        (_docstring_match_score(obj, target), qualname, obj)
        for qualname, obj in matches
    ]
    #
    scored.sort(key=lambda item: item[0], reverse=True)
    best_score = scored[0][0]
    best_matches = [item for item in scored if item[0] == best_score]
    #
    return best_matches[0][2]


VAR_ARGS = (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)


def _prepare_docstring(obj: Any) -> list[str]:
    """Edit the args sections for :param:."""
    doc_lines = prepare_docstring(obj.__doc__)
    #
    params = inspect.signature(obj).parameters
    arg_names = [
        name for name, param in params.items() if param.kind not in VAR_ARGS
    ]
    # types not in the signature are those that were added via the
    # ``_docstring.interpd`` decorator.
    annotations = get_type_annotations(obj)
    annotations = {
        k: v
        for k, v in annotations.items()
        if k not in arg_names and k != RETURN_ANNOTATION
    }
    if not annotations:
        return doc_lines
    # find the lines with <indent>+argname: for each argument
    arg_positions = {
        line.split(":", 1)[0].lstrip(): idx
        for idx, line in enumerate(doc_lines)
        if any(line.lstrip().startswith(f"{name}:") for name in annotations)
    }
    if not arg_positions:
        return doc_lines
    # add type annotations
    for arg_name, idx in arg_positions.items():
        arg_type = annotations.get(arg_name)
        if isinstance(arg_type, InitVar):
            arg_type = arg_type.type
        typestring = restify(arg_type, "smart")
        type_aliases = {
            full_name: short_name
            for full_name, short_name in TYPE_ALIASES.items()
            if full_name in typestring
        }
        for full_name, short_name in type_aliases.items():
            typestring = typestring.replace(full_name, short_name)
        doc_lines[idx] = doc_lines[idx].replace(
            f"{arg_name}:", f"{arg_name} ({typestring}):"
        )
    # remove kwargs section if it exists
    idx = next(
        (
            i
            for i, line in enumerate(doc_lines)
            if line.lstrip().startswith("**kwargs:")
        ),
        None,
    )
    if idx is None:
        return doc_lines
    #
    to_remove = []
    for j in range(idx, len(doc_lines)):
        if doc_lines[j] == "":
            break
        to_remove.append(j)
    #
    return [line for idx, line in enumerate(doc_lines) if idx not in to_remove]


# pylint: disable=unused-argument
def sphinx_elements_to_skip(
    app,  # noqa: ARG001
    what,
    name,
    obj,
    skip,
    options,  # noqa: ARG001
):
    """Skip private and inherited elements from the docs autoapi."""
    #
    if what in ("module", "package") and (
        any(module in name for module in MODULES_TO_SKIP)
    ):
        docs_logger(f"Skipping module {name}", "info", what, name, obj)
        return True
    if (
        what in INHERITED_ELEMENTS_TO_SKIP
        and obj.inherited
        and ("._" in name or name.endswith("with_traceback"))
    ) or any(what == a and name.endswith(b) for a, b in NAMES_TO_SKIP):
        return True
    return skip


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
                docs_logger(
                    f"Adding raw_mimetype to {ipath} cell {cellid}", "info"
                )
                metadata["raw_mimetype"] = "text/restructuredtext"
                edited = True

        if edited:
            nbf.write(ntbk, ipath)
