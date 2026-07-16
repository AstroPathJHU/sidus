"""force substitutions for interpreted docstrings."""

from autoapi import _astroid_utils
from sphinx.application import Sphinx

import sidus
from sidus.shared._docs import _docstring as sdocs

PKG_INDEX = sdocs.get_package_index(sidus)


# pylint: unused-argument
def process_args_docstring(app, what, name, obj, options, lines):
    """Process the docstring to replace arg sections."""
    obj = sdocs.find_object_to_process(PKG_INDEX, what, name, lines)
    if not obj:
        return
    lines[:] = sdocs._prepare_docstring(obj)


def setup(sphinx: Sphinx):
    """Sphinx extension setup."""
    _astroid_utils._resolve_annotation = sdocs._resolve_annotation
    sphinx.connect("builder-inited", sdocs.preprocess_notebooks)
    sphinx.connect("autoapi-skip-member", sdocs.sphinx_elements_to_skip)
    sphinx.connect(
        "autodoc-process-docstring", process_args_docstring, priority=99
    )
    sphinx.add_directive_to_domain(
        "py", "function", sdocs.LabeledPyFunction, override=True
    )
    sphinx.add_directive_to_domain(
        "py", "method", sdocs.LabeledPyMethod, override=True
    )
    sphinx.add_directive_to_domain(
        "py", "attribute", sdocs.LabeledPyAttribute, override=True
    )
    sphinx.add_directive(
        "autoapisummary", sdocs.AutoapiSummaryNoSignature, override=True
    )

    return {"parallel_read_safe": True, "parallel_write_safe": True}
