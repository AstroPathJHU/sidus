"""
Holds the ElementHandler class for resolved access.
"""

from spatialdata import SpatialData

from sidus.tools.sdata_utils._elements import (
    BaseElementSpec,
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
        data = resolve_elements(*args, **kwargs)
        #
        self.sdata: SpatialData = data[0]
        """
        Resolved SpatialData object, which may be a subset of the input data.
        """
        self.elements: list[BaseElementSpec] = data[1]
        """List of resolved element specifications from input args."""
        self.context: SpatialContext = data[2]
        """Resolved spatial context for elements selected."""

        self.images: ImageHandler | None = self._make_handler(
            "images", ImageHandler
        )
        self.labels: ImageHandler | None = self._make_handler(
            "labels", ImageHandler
        )
        self.shapes: ShapesHandler | None = self._make_handler(
            "shapes", ShapesHandler
        )
        self.points: ShapesHandler | None = self._make_handler(
            "points", ShapesHandler
        )
        self.tables: TablesHandler | None = self._make_handler(
            "tables", TablesHandler
        )

    def _elements_for(
        self, element_type: DataElementType
    ) -> list[BaseElementSpec]:
        return [
            element
            for element in self.elements
            if element.element_type == element_type
        ]

    def _make_handler(self, element_type, handler_cls):
        if (
            self.element_types is not None
            and element_type not in self.element_types
        ):
            return None

        return handler_cls(
            self.sdata, self._elements_for(element_type), context=self.context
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
