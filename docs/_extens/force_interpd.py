# pylint: skip-file

"""
force substitutions for interpreted docstrings
"""

from __future__ import annotations

import inspect
from importlib import import_module
import pkgutil
from pathlib import Path
from typing import MethodWrapperType, MethodDescriptorType, types

import nbformat as nbf
from sphinx.util.docstrings import prepare_docstring
from sphinx.util.typing import stringify_annotation

from sidus.shared._docs._docstring import interpd
import sidus

#
modules = [
    m for m in pkgutil.walk_packages(sidus.__path__, sidus.__name__ + ".")
]
#
classes = []
#
for module in modules:
    mod = import_module(module.name)
    classes += inspect.getmembers(mod, inspect.isclass)


def elements_to_skip(app, what, name, obj, skip, options):
    if what == "package" and "_docs" in name:
        return True
    if what in ("attribute", "method", "data", "property") and obj.inherited:
        if "._" in name or name.endswith("with_traceback"):
            return True
    return skip


def find_attr(name):
    #
    for module in modules:
        mod = import_module(module.name)
        if hasattr(mod, name):
            return getattr(mod, name)
    for class_ in classes:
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
        isinstance(
            obj, (MethodDescriptorType, MethodWrapperType, types.MethodType)
        )
        or obj.__doc__ is None
        or "doc" in getattr(obj, "__name__", "")
        or (name.startswith("__") and name.endswith("__"))
    ):
        return False
    return obj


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


def process_docstring(app, what, name, obj, options, lines):
    #
    obj = should_process(what, obj, name)
    #
    if not obj:
        return
    #
    obj = interpd(obj)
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
            lines[idx] = update_arg_line(obj, line_content, arg_name)
        else:
            lines[idx] = f"    {line_content}"
        #
    for index in sorted(lines_to_remove, reverse=True):
        del lines[index]


def preprocess_notebooks(app):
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


def setup(sphinx):
    sphinx.connect("autoapi-skip-member", elements_to_skip)
    sphinx.connect("autodoc-process-docstring", process_docstring)
    sphinx.connect("builder-inited", preprocess_notebooks)
