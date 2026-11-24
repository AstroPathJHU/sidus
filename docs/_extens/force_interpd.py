"""force substitutions for interpreted docstrings."""

# pylint: skip-file

import inspect
from dataclasses import InitVar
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
PKG_PREFIX = f"{sidus.__name__}."
logger = logging.getLogger(__name__)
LOG_PREFIX = colorize("bold", f"[{sidus.__name__}-docs]")


def _resolve_annotation(annotation: astroid.nodes.NodeNG) -> str:
    """Resolve type annotation to string, handling Ellipsis."""
    if isinstance(annotation, astroid.nodes.Const) and annotation.value is Ellipsis:
        return "..."

    return _original_resolve_annotation(annotation)


class _Labeled:
    """Prefix a signature with its object type unless Sphinx adds a keyword itself."""

    def get_signature_prefix(self, sig: str) -> list[nodes.Node]:
        return super().get_signature_prefix(sig) or [
            addnodes.desc_sig_keyword("", self.objtype),
            addnodes.desc_sig_space(),
        ]


class LabeledPyFunction(_Labeled, PyFunction):
    """A function directive labeled ``function``."""


class LabeledPyMethod(_Labeled, PyMethod):
    """A method directive labeled ``method``."""


class LabeledPyAttribute(_Labeled, PyAttribute):
    """An attribute directive labeled ``attribute``."""


def docs_logger(
    msg, _type="warning", what=None, name=None, obj=None, *, raise_exception=False
):
    """Get a logger for the docs."""
    # we don't want to import the sidus logger to avoid circular imports
    # but we need to log things for docstrings, so we will use the root
    # logger and set the level to INFO, this way we can use the logger without
    # worrying about circular imports and we can still see the logs if needed

    logger = logging.getLogger(__name__)
    prefix = colorize("bold", f"[{PKG_PREFIX}-docs] ")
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
    if what in ("module", "package") and (
        any(module in name for module in sdocs.MODULES_TO_SKIP)
    ):
        logger.info("%s %s", LOG_PREFIX, colorize("darkgreen", f"Skipping module {name}"))
        return True
    _, sep, after = name.rpartition(".")
    if obj.inherited and (
        not obj.obj["inherited_from"]["full_name"].startswith(PKG_PREFIX)
        or (what in sdocs.INHERITED_ELEMENTS_TO_SKIP and obj.name.startswith("_"))
    ):
        return True
    return skip


def _docstring_match_score(obj, target):
    """Score how well *obj*'s docstring matches incoming Sphinx lines."""
    candidate = prepare_docstring(getattr(obj, "__doc__", None) or "")
    if candidate == target:
        return len(candidate)
    if len(candidate) > len(target):
        return len([line for line in candidate if line in target and line.strip()])
    return len([line for line in target if line in candidate and line.strip()])


def find_object_to_process(pkg_index, what, name, lines):
    """Find the package object whose docstring AutoAPI is rendering."""
    if what not in pkg_index or not any(
        sdocs._KwdocSubstitution.SUB_RE.search(line) for line in lines
    ):
        return None
    #
    matches = {
        qualname: obj
        for qualname, obj in pkg_index[what].items()
        if qualname.endswith(f".{name}")
    }
    if len(matches) > 1 and what != "method":
        found = ", ".join(matches)
        msg = f"Ambiguous {what} {name!r}; found: {found!r}"
        raise ValueError(msg)
    #
    target = prepare_docstring("\n".join(lines))
    return max(
        matches.values(),
        key=lambda obj: _docstring_match_score(obj, target),
        default=None,
    )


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
        k: v
        for k, v in annotations.items()
        if k not in arg_names and k != sdocs.RETURN_ANNOTATION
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
        for full_name, short_name in sdocs.TYPE_ALIASES.items():
            typestring = typestring.replace(full_name, short_name)
        doc_lines[idx] = doc_lines[idx].replace(f"{arg_name}:", f"{arg_name} ({typestring}):")
    # remove kwargs section if it exists
    idx = next(
        (i for i, line in enumerate(doc_lines) if line.lstrip().startswith("**kwargs:")),
        None,
    )
    if idx is None:
        return doc_lines
    end = next((j for j in range(idx, len(doc_lines)) if doc_lines[j] == ""), len(doc_lines))
    return doc_lines[:idx] + doc_lines[end:]


PKG_INDEX = sdocs.get_package_index(sidus)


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
