# pylint: skip-file

"""
force substitutions for interpreted docstrings
"""

from __future__ import annotations

import inspect
from importlib import import_module
import pkgutil
from typing import MethodWrapperType, MethodDescriptorType

from sphinx.util.docstrings import prepare_docstring
from sphinx.util.typing import stringify_annotation
from spatialdata import SpatialData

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

# don't document SpatialData elements
spatialdata_elements = [
    f".{spatialdata_element}"
    for spatialdata_element in dir(SpatialData)
    if spatialdata_element.startswith("_") is False
    and spatialdata_element != "query"
]

inherited_elements_to_skip = tuple(["with_traceback"] + spatialdata_elements)


def elements_to_skip(app, what, name, obj, skip, options):
    if what == "package" and "_docs" in name:
        return True
    if what in ("attribute", "method", "data", "property") and obj.inherited:
        if "._" in name or name.endswith(inherited_elements_to_skip):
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
        if hasattr(arg_type, "type"):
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
    if what in ("class", "function"):  # "method",
        # class method in resolution mapping breaks
        # possible solution here
        #  https://stackoverflow.com/a/70311041
        #
        obj = find_attr(name)
        if (
            isinstance(obj, (MethodDescriptorType, MethodWrapperType))
            or obj.__doc__ is None
            or "doc" in obj.__name__
            or (name.startswith("__") and name.endswith("__"))
        ):
            return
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


def setup(sphinx):
    sphinx.connect("autoapi-skip-member", elements_to_skip)
    sphinx.connect("autodoc-process-docstring", process_docstring)
