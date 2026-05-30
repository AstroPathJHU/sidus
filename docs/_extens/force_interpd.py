"""force substitutions for interpreted docstrings."""

from __future__ import annotations

import inspect

from sphinx.util.docstrings import prepare_docstring

import sidus
from sidus.shared._docs import _docstring as sdocs

MODULES, CLASSES, FUNCTIONS, METHODS = sdocs.get_package_index(sidus)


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


def _select_best_match(matches, lines=None):
    """Select the best object match for a Sphinx docstring event."""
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
    # the best next improvement here would probably be to validate that
    # all matches are indeed the same vs just comparing to the target
    # But I think its okay to assume that they are. If we are using the
    # same method name all over the place, especially without
    # significantly different docstrings, then we are doing
    # something wrong.
    return best_matches[0][2]


def should_process(what: str, name: str, lines=None):
    """Find a package object by fully qualified or short name."""
    if what == "class":
        objects = CLASSES
    elif what == "function":
        objects = FUNCTIONS
    elif what == "method":
        objects = METHODS
    else:
        return False
    #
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
        raise ValueError(
            f"Ambiguous {what} {name!r}; found: "
            f"{', '.join(qualname for qualname, _ in matches)}"
        )
    #
    return _select_best_match(matches, lines)


# pylint: disable=too-many-branches, unused-argument
def process_args_docstring(app, what, name, obj, options, lines):
    """Process the docstring to replace arg sections."""
    #
    if obj is not None:
        raise ValueError(
            f"Expected obj to be None, got {str(obj)} - ({type(obj)})"
        )
    obj = should_process(what, name, lines)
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
            if indent == sdocs.INDENT:
                in_kwargs_section = False
            else:
                lines_to_remove.append(idx)
                continue
        #
        if indent == sdocs.INDENT:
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
