"""Defines base datahandlers for ``sidus`` that work on the data elements."""

from sidus.tools.handlers._annotated import ShapesHandler
from sidus.tools.handlers._handler import ElementHandler, get_element_handler
from sidus.tools.handlers._images import ImageHandler
from sidus.tools.handlers._tables import (
    TablesAnalyzer,
    TablesFilter,
    TablesHandler,
)

__all__ = (
    "ElementHandler",
    "ImageHandler",
    "ShapesHandler",
    "TablesAnalyzer",
    "TablesFilter",
    "TablesHandler",
    "get_element_handler",
)
