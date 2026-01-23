# pylint: skip-file

"""
force substitutions for interpreted docstrings
"""

from __future__ import annotations

from importlib import import_module
from warnings import warn

from sphinx.util.docstrings import prepare_docstring

from sidus.shared._docs import _docstring as sdocs
import sidus

MODULES, CLASSES = sdocs.get_modules_and_classes(sidus)


def find_attr(name):
    """Find an attribute by name in the loaded modules and classes."""
    for module in MODULES:
        mod = import_module(module.name)
        if hasattr(mod, name):
            return getattr(mod, name)
    for class_ in CLASSES:
        if hasattr(class_[1], name):
            return getattr(class_[1], name)
    return None


def should_process(what, obj, name):
    #
    if what not in ("class", "function", "method"):
        return False
    #
    obj = find_attr(name)

    if (
        isinstance(obj, sdocs.NON_WRITABLE_TYPES)
        or obj.__doc__ is None
        or "doc" in getattr(obj, "__name__", "")
        or (hasattr(obj, "__self__") and what == "method")
        or (name.startswith("__") and name.endswith("__"))
    ):
        return False
    return obj


def process_args_docstring(app, what, name, obj, options, lines):
    """Process the docstring to replace arg sections."""
    #
    obj = should_process(what, obj, name)
    #
    if not obj:
        return
    #
    try:
        obj = sdocs.interpd(obj)
    except Exception as e:
        warn(f"Error processing docstring for {str(obj)}: {e}")
        return
    #
    lines[:] = prepare_docstring(obj.__doc__)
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
            lines[idx] = sdocs.update_arg_line(obj, line_content, arg_name)
        else:
            lines[idx] = f"    {line_content}"
        #
    for index in sorted(lines_to_remove, reverse=True):
        del lines[index]


def setup(sphinx):
    sphinx.connect("autoapi-skip-member", sdocs.sphinx_elements_to_skip)
    sphinx.connect("autodoc-process-docstring", process_args_docstring)
    sphinx.connect("builder-inited", sdocs.preprocess_notebooks)
