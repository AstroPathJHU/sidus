"""
Holds the ElementHandler class for resolved access.
"""

from spatialdata import SpatialData

from sidus.tools.sdata_utils._elements import (
    BaseElement,
    DataElementType,
    SpatialContext,
)
from sidus.tools.sdata_utils._element_resolver import resolve_elements
from sidus.tools.sdata_utils._images import ImageHandler
from sidus.tools.sdata_utils._shapes import ShapesHandler
from sidus.tools.sdata_utils._tables import TablesHandler


class ElementHandler:
    """
    Resolved data access object.
    """

    def __init__(self, *args, **kwargs):
        #
        sdata, elements, context = resolve_elements(*args, **kwargs)
        #
        self.sdata: SpatialData = sdata
        """
        Resolved SpatialData object, which may be a subset of the input data.
        """
        self.elements: list[BaseElement] = elements
        """List of resolved element specifications from input args."""
        self.context: SpatialContext = context
        """Resolved spatial context for elements selected."""

        self.images: ImageHandler = self._make_handler(
            DataElementType.IMAGES, ImageHandler
        )
        self.labels: ImageHandler = self._make_handler(
            DataElementType.LABELS, ImageHandler
        )
        self.shapes: ShapesHandler = self._make_handler(
            DataElementType.SHAPES, ShapesHandler
        )
        self.points: ShapesHandler = self._make_handler(
            DataElementType.POINTS, ShapesHandler
        )
        self.tables: TablesHandler = self._make_handler(
            DataElementType.TABLES, TablesHandler
        )

    @property
    def samples(self) -> list[str | None]:
        """
        Return selected sample identifiers.
        """
        return list(
            dict.fromkeys(element.sampleid for element in self.elements)
        )

    @property
    def element_ids(self) -> list[str]:
        """
        Return selected element identifiers.
        """
        return [element.element_id for element in self.elements]

    @property
    def element_types(self) -> list[DataElementType]:
        """
        Return selected element types.
        """
        return [element.element_type for element in self.elements]

    @property
    def coordinate_system(self) -> str | None:
        """
        Return the coordinate system for the selected elements.
        """
        return self.context.coordinate_system

    @coordinate_system.setter
    def coordinate_system(self, value: str | None):
        """
        Set the coordinate system for the selected elements.
        """
        self.context.coordinate_system = value

    def _elements_for(self, element_type: DataElementType) -> list[BaseElement]:
        return [
            element
            for element in self.elements
            if element.element_type == element_type
        ]

    def _make_handler(self, element_type, handler_cls):
        return handler_cls(
            self.sdata, self._elements_for(element_type), context=self.context
        )
