"""Defines base datahandlers for ``sidus`` that work on the data elements."""

from sidus.tools.handlers._annotated import PointsHandler, ShapesHandler
from sidus.tools.handlers._handler import ElementHandler, get_element_handler
from sidus.tools.handlers._images import ImageHandler
from sidus.tools.handlers._labels import LabelsHandler
from sidus.tools.handlers._tables import TablesAnalyzer, TablesHandler

__all__ = (
    "ElementHandler",
    "ImageHandler",
    "LabelsHandler",
    "PointsHandler",
    "ShapesHandler",
    "TablesAnalyzer",
    "TablesHandler",
    "get_element_handler",
)
