"""force substitutions for interpreted docstrings."""

# pylint: skip-file

import inspect
import pkgutil
import re
from collections import OrderedDict
from dataclasses import InitVar
from importlib import import_module
from types import ModuleType
from typing import Any

from autoapi import _astroid_utils
import astroid.nodes
from docutils import nodes
from sphinx import addnodes
from sphinx.application import Sphinx
from sphinx.domains.python import PyAttribute, PyFunction, PyMethod
from sphinx.util import logging
from sphinx.util.console import colorize
from sphinx.util.docstrings import prepare_docstring
from sphinx.util.typing import restify

import sidus
from sidus.shared._docs import _docstring as sdocs

_original_resolve_annotation = _astroid_utils._resolve_annotation


def _resolve_annotation(annotation: astroid.nodes.NodeNG) -> str:
    """Resolve type annotation to string, handling Ellipsis."""
    if isinstance(annotation, astroid.nodes.Const) and annotation.value is Ellipsis:
        return "..."

    return _original_resolve_annotation(annotation)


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

        special = {"abstract", "abstractmethod", "async", "classmethod", "final", "staticmethod"}

        if not special.intersection(self.options):
            prefix[:0] = [addnodes.desc_sig_keyword("", "method"), addnodes.desc_sig_space()]

        return prefix


def docs_logger(msg, _type="warning", what=None, name=None, obj=None, *, raise_exception=False):
    """Get a logger for the docs."""
    # we don't want to import the sidus logger to avoid circular imports
    # but we need to log things for docstrings, so we will use the root
    # logger and set the level to INFO, this way we can use the logger without
    # worrying about circular imports and we can still see the logs if needed

    logger = logging.getLogger(__name__)
    prefix = colorize("bold", "[sidus-docs] ")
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
        logger.error("%s Invalid log type: %s - message: %s", prefix, _type, msg)
        msg = f"Invalid log type: {_type}"
        raise ValueError(msg)


# pylint: disable=unused-argument
def sphinx_elements_to_skip(app, what, name, obj, skip, options):  # noqa: ARG001
    """Skip private and inherited elements from the docs autoapi."""
    #
    if what in ("module", "package") and (any(module in name for module in sdocs.MODULES_TO_SKIP)):
        docs_logger(f"Skipping module {name}", "info", what, name, obj)
        return True
    if (
        what in sdocs.INHERITED_ELEMENTS_TO_SKIP
        and obj.inherited
        and ("._" in name or name.endswith("with_traceback"))
    ) or any(what == a and name.endswith(b) for a, b in sdocs.NAMES_TO_SKIP):
        return True
    return skip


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
        isinstance(obj, sdocs.NON_WRITABLE_TYPES)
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
    return {"class": pkg_classes, "function": pkg_functions, "method": pkg_methods}


def _docstring_match_score(obj, target):
    """Score how well *obj*'s docstring matches incoming Sphinx lines."""
    candidate = prepare_docstring(getattr(obj, "__doc__", None) or "")
    if candidate == target:
        return len(candidate)
    if len(candidate) > len(target):
        return len([line for line in candidate if line in target and line.strip()])
    return len([line for line in target if line in candidate and line.strip()])


def find_object_to_process(
    pkg_index: dict[str, dict[str, Any]],
    what: str,
    name: str,
    lines: list[str],
):
    """Find a package object by fully qualified or short name."""
    if not any(re.findall(sdocs._KwdocSubstitution.SUB_RE, line) for line in lines):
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
            (qualname, obj) for qualname, obj in objects.items() if qualname.endswith("." + name)
        ]
    #
    if len(matches) == 0:
        return False
    #
    if len(matches) == 1:
        return matches[0][1]
    #
    if what != "method":
        msg = f"Ambiguous {what} {name!r}; found: {', '.join(qualname for qualname, _ in matches)}"
        raise ValueError(msg)
    #
    target = prepare_docstring("\n".join(lines or []))
    scored = [(_docstring_match_score(obj, target), qualname, obj) for qualname, obj in matches]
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
    arg_names = [name for name, param in params.items() if param.kind not in VAR_ARGS]
    # types not in the signature are those that were added via the
    # ``_docstring.interpd`` decorator.
    annotations = sdocs.get_type_annotations(obj)
    annotations = {
        k: v for k, v in annotations.items() if k not in arg_names and k != sdocs.RETURN_ANNOTATION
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
            for full_name, short_name in sdocs.TYPE_ALIASES.items()
            if full_name in typestring
        }
        for full_name, short_name in type_aliases.items():
            typestring = typestring.replace(full_name, short_name)
        doc_lines[idx] = doc_lines[idx].replace(f"{arg_name}:", f"{arg_name} ({typestring}):")
    # remove kwargs section if it exists
    idx = next(
        (i for i, line in enumerate(doc_lines) if line.lstrip().startswith("**kwargs:")),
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


PKG_INDEX = get_package_index(sidus)


def process_args_docstring(app, what, name, obj, options, lines):
    """Process the docstring to replace arg sections."""
    obj = find_object_to_process(PKG_INDEX, what, name, lines)
    if not obj:
        return
    lines[:] = _prepare_docstring(obj)


def setup(sphinx: Sphinx):
    """Sphinx extension setup."""
    _astroid_utils._resolve_annotation = _resolve_annotation
    sphinx.connect("autoapi-skip-member", sphinx_elements_to_skip)
    sphinx.connect("autodoc-process-docstring", process_args_docstring, priority=99)
    sphinx.add_directive_to_domain("py", "function", LabeledPyFunction, override=True)
    sphinx.add_directive_to_domain("py", "method", LabeledPyMethod, override=True)
    sphinx.add_directive_to_domain("py", "attribute", LabeledPyAttribute, override=True)

    return {"parallel_read_safe": True, "parallel_write_safe": True}
