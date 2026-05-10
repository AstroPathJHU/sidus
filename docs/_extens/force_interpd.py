# pylint: skip-file

"""
force substitutions for interpreted docstrings
"""

from __future__ import annotations

import inspect
from sphinx.util.docstrings import prepare_docstring

from sidus.shared._docs import _docstring as sdocs
import sidus

MODULES, CLASSES, FUNCTIONS, METHODS = sdocs.get_package_index(sidus)
AMBIGUOUS_NAMES_CACHE = set()


def should_process(what: str, name: str):
    """Find a package object by fully qualified or short name."""

    if what == "class":
        all_objects = CLASSES
    elif what == "function":
        all_objects = FUNCTIONS
    elif what == "method":
        all_objects = METHODS
    else:
        return False

    # Prefer exact fully qualified lookup.
    if name in all_objects:
        return all_objects[name]

    # Fall back to short-name lookup.
    matches = []

    for qualname, obj in all_objects.items():
        if qualname.endswith("." + name):
            matches.append(obj)

    # check if any returned None and return bool instead of None
    if any(match is None for match in matches):
        return False

    if not matches:
        return None

    if len(matches) == 1:
        return matches[0]
    #
    options = set(
        [
            f"{obj.__module__}.{getattr(obj, '__qualname__', name)}"
            for obj in matches
        ]
    )
    #
    if len(options) > 1 and name not in AMBIGUOUS_NAMES_CACHE:
        AMBIGUOUS_NAMES_CACHE.add(name)
        kwds = {"what": what, "name": name}
        sdocs._docs_logger(
            "Ambiguous object name, will use first match. "
            f"matches: {options}.",
            **kwds,
        )
    #
    return should_process(what, list(options)[0])


def process_args_docstring(app, what, name, obj, options, lines):
    """Process the docstring to replace arg sections."""
    #
    if obj is not None:
        raise ValueError(
            f"Expected obj to be None, got {str(obj)} - ({type(obj)})"
        )
    obj = should_process(what, name)
    #
    if not obj:
        return
    #
    kwds = {"what": what, "name": name, "obj": obj}
    #
    try:
        if not (
            inspect.getattr_static(obj, "__self__", None) is not None
            and what == "method"
        ):
            obj = sdocs.interpd(obj)
    except Exception as e:
        sdocs._docs_logger(
            f"Error processing docstring for {obj}: {e}", _type="error", **kwds
        )
        raise ValueError(f"Error processing docstring for {obj}: {e}") from e
    #
    lines[:] = prepare_docstring(obj.__doc__)
    annotations = sdocs._get_type_annotations(obj)
    #
    is_args_section = False
    lines_to_remove = []
    in_kwargs_section = False
    arg_names = []
    # edit the args sections for :param:
    for idx, line in enumerate(lines):
        #
        if "Args:" in line:
            lines[idx] = ""
            is_args_section = True
            continue
        #
        if not is_args_section:
            continue
        #
        if line == "":  # end of args
            break
        #
        if line.strip().startswith("**kwargs:"):
            in_kwargs_section = True
            lines_to_remove.append(idx)
            continue
        #
        indent = len(line) - len(line.lstrip())
        line_content = line.lstrip()
        #
        if in_kwargs_section:
            if indent == 4:
                in_kwargs_section = False
            else:
                lines_to_remove.append(idx)
                continue
        #
        if indent == 4:
            arg_name = line_content.split(":", 1)[0]
            if arg_name in arg_names:
                in_kwargs_section = True
                lines_to_remove.append(idx)
                continue
            arg_names.append(arg_name)
            lines[idx] = sdocs.update_arg_line(
                annotations, line_content, arg_name, kwds
            )
        else:
            lines[idx] = f"    {line_content}"
        #
    for index in sorted(lines_to_remove, reverse=True):
        del lines[index]


def setup(sphinx):
    sphinx.connect("autoapi-skip-member", sdocs.sphinx_elements_to_skip)
    sphinx.connect("autodoc-process-docstring", process_args_docstring)
    sphinx.connect("builder-inited", sdocs.preprocess_notebooks)
