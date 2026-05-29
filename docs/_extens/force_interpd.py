"""force substitutions for interpreted docstrings."""

from __future__ import annotations

import inspect

from sphinx.util.docstrings import prepare_docstring

import sidus
from sidus.shared._docs import _docstring as sdocs

MODULES, CLASSES, FUNCTIONS, METHODS = sdocs.get_package_index(sidus)


def should_process(what: str, name: str):
    """Find a package object by fully qualified or short name."""
    if what == "class":
        objects = CLASSES
    elif what == "function":
        objects = FUNCTIONS
    elif what == "method":
        objects = METHODS
    else:
        return False
    # Prefer exact fully qualified lookup.
    if name in objects:
        return objects[name]
    # Fall back to short-name lookup.
    match = None
    obj = None
    # Modules should be processed in alphabetic order so we should
    # be able to get the first one that matches the short name.
    for qualname in objects:
        if qualname.endswith("." + name):
            match = qualname
            break
    #
    if match is None:
        return False
    #
    if name not in match:
        raise ValueError(
            f"EXPECTED match for {what} '{name}' in {match}, but not found"
            "in match."
        )
    #
    obj = objects.pop(match)
    #
    if obj is None:
        return False
    #
    return obj


# pylint: disable=too-many-branches, unused-argument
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
        sdocs.docs_logger(
            f"Error processing docstring for {obj}: {e}", _type="error", **kwds
        )
        raise ValueError(f"Error processing docstring for {obj}: {e}") from e
    #
    lines[:] = prepare_docstring(obj.__doc__)
    annotations = sdocs.get_type_annotations(obj)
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
    """Sphinx extension setup."""
    sphinx.connect("autoapi-skip-member", sdocs.sphinx_elements_to_skip)
    sphinx.connect("autodoc-process-docstring", process_args_docstring)
    sphinx.connect("builder-inited", sdocs.preprocess_notebooks)
