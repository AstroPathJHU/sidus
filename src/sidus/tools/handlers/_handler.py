"""Holds the ElementHandler class for resolved access."""

from collections.abc import Sequence
from typing import Self

from spatialdata import SpatialData

from sidus.shared.utils._spatial import BBox, BBoxInputType
from sidus.shared.utils.sdata_utils import lookup_element
from sidus.tools.elements._elements import (
    DataElementType,
    ImagesElement,
    LabelsElement,
    PointsElement,
    ShapesElement,
    SpatialContext,
    TablesElement,
)
from sidus.tools.elements._resolver import resolve_elements
from sidus.tools.handlers._annotated import PointsHandler, ShapesHandler
from sidus.tools.handlers._handler_base import UpdateScope
from sidus.tools.handlers._images import ImageHandler
from sidus.tools.handlers._tables import TablesFilter, TablesHandler


class ElementHandler:
    """Resolved data access object."""

    def __init__(
        self,
        sdata: SpatialData,
        elements: Sequence[
            ImagesElement
            | LabelsElement
            | ShapesElement
            | PointsElement
            | TablesElement
        ],
        context: SpatialContext,
    ):
        self.sdata: SpatialData = sdata
        """
        Resolved SpatialData object, which may be a subset of the input data.
        """
        self.elements: list[
            ImagesElement
            | LabelsElement
            | ShapesElement
            | PointsElement
            | TablesElement
        ] = list(elements)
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
        self.points: PointsHandler = self._make_handler(
            DataElementType.POINTS, PointsHandler
        )
        self.tables: TablesHandler = self._make_handler(
            DataElementType.TABLES, TablesHandler
        )

    @classmethod
    def from_inputs(cls, *args, **kwargs):
        """Build a local-scope handler by normalizing and resolving inputs."""
        sdata, elements, context = resolve_elements(*args, **kwargs)
        return cls(sdata, elements, context)

    @property
    def samples(self) -> list[str | None]:
        """Return selected sample identifiers."""
        return list(
            dict.fromkeys(element.sampleid for element in self.elements)
        )

    @property
    def element_ids(self) -> list[str]:
        """Return selected element identifiers."""
        return [element.element_id for element in self.elements]

    @property
    def element_types(self) -> list[DataElementType]:
        """Return selected element types."""
        return [element.element_type for element in self.elements]

    @property
    def coordinate_system(self) -> str | None:
        """Return the coordinate system for the selected elements."""
        return self.context.coordinate_system

    @coordinate_system.setter
    def coordinate_system(self, value: str | None):
        """Set the coordinate system for the selected elements."""
        if self.context.coordinate_system == value:
            return
        #
        self.context.coordinate_system = value
        #
        for element in self.elements:
            if element.element_type == DataElementType.TABLES:
                continue
            element.coordinate_system = value
            element.bounds = None
            element.bbox = None

    def elements_for(
        self, element_type: DataElementType
    ) -> list[
        ImagesElement
        | LabelsElement
        | ShapesElement
        | PointsElement
        | TablesElement
    ]:
        """Return list of elements for a given element type."""
        return [
            element
            for element in self.elements
            if element.element_type == element_type
        ]

    def _make_handler(self, element_type, handler_cls):
        return handler_cls(
            self.sdata, self.elements_for(element_type), context=self.context
        )

    def handler_for_element_type(
        self, element_type: DataElementType, *, spatial: bool = False
    ) -> ImageHandler | ShapesHandler | PointsHandler | TablesHandler | None:
        """Return the typed handler for an element type."""
        if element_type == DataElementType.IMAGES:
            return self.images
        if element_type == DataElementType.LABELS:
            return self.labels
        if element_type == DataElementType.SHAPES:
            return self.shapes
        if element_type == DataElementType.POINTS:
            return self.points
        if element_type == DataElementType.TABLES and not spatial:
            return self.tables
        return None

    def _get_element_bounds(
        self,
        element: (
            ImagesElement
            | LabelsElement
            | ShapesElement
            | PointsElement
            | TablesElement
        ),
    ) -> BBox | None:
        """Return spatial extent for one selected spatial element."""
        handler = self.handler_for_element_type(
            element.element_type, spatial=True
        )
        if handler is None:
            return None
        return handler.get_bounds(
            element_id=element.element_id, scope=UpdateScope.ELEMENT
        )

    def set_global_bounds(self) -> None:
        """Compute and cache context bounds across selected spatial elements."""
        if not self.elements:
            msg = (
                "No elements found for provided inputs. Cannot determine "
                "bounds. Please verify input data and element selection "
                "parameters."
            )
            raise ValueError(msg)
        boxes: list[BBox] = []
        for element in self.elements:
            bbox = self._get_element_bounds(element)
            if bbox is not None:
                boxes.append(bbox)

        if not boxes:
            msg = (
                "Could not determine bounds across selected spatial "
                "elements. Please provide bbox or bounds for at least one "
                "spatial element."
            )
            raise ValueError(msg)
        self.context.bounds = BBox(
            ymin=min(box.ymin for box in boxes),
            ymax=max(box.ymax for box in boxes),
            xmin=min(box.xmin for box in boxes),
            xmax=max(box.xmax for box in boxes),
        )

    def get_global_bounds(
        self,
        bbox: BBox | BBoxInputType | None = None,
    ) -> BBox | None:
        """Return explicit bbox, cached context bounds, or computed extent."""
        if bbox is not None:
            return BBox.from_input(bbox)
        #
        if self.context.bounds is not None:
            return self.context.bounds
        #
        self.set_global_bounds()
        return self.context.bounds

    def lookup_element(
        self,
        element_type: DataElementType | None = None,
        label: str | None = None,
        sampleid: str | int | None = None,
        expected: int | None = None,
        *,
        exclusive_label: bool = False,
    ) -> list[str]:
        """Return elements matching a given label and/or sampleid."""
        if element_type is None:
            return lookup_element(
                self.element_ids,
                label=label,
                sampleid=sampleid,
                expected=expected,
                exclusive_label=exclusive_label,
            )
        #
        handler = self.handler_for_element_type(element_type)
        return handler.lookup_element(
            label=label,
            sampleid=sampleid,
            expected=expected,
            exclusive_label=exclusive_label,
        )

    def get_sample_context(
        self,
        sampleid: str | None,
        *,
        coordinate_system: str | bool | None = None,
    ) -> Self:
        """Return a new handler with only elements from a given sample.

        Args:
            sampleid: Sample identifier to filter by, if None only one sample
                must be present in the handler's elements and will be returned.
            coordinate_system: Coordinate system to use for the sample handler.
        """
        if sampleid is None:
            if len(self.samples) > 1:
                msg = (
                    "Multiple samples found in handler elements. Please "
                    "specify a sampleid to disambiguate."
                )
                raise ValueError(msg)
            sampleid = self.samples[0]
        #
        sample_element_ids = self.lookup_element(sampleid=sampleid)
        sample_elements = [
            element
            for element in self.elements
            if element.element_id in sample_element_ids
        ]
        #
        context = SpatialContext.from_resolved_elements(
            self.sdata, sample_elements, coordinate_system=coordinate_system
        )
        #
        return ElementHandler(
            sdata=self.sdata, elements=sample_elements, context=context
        )

    def tables_filter(self, *args, **kwargs) -> TablesFilter:
        """Get a :class:`~.TablesFilter` instance for the specified table."""
        return TablesFilter.from_handler(self.tables, *args, **kwargs)


def get_element_handler(*args, **kwargs) -> ElementHandler:
    """Convenience function to build an ElementHandler from input args.

    Args:
        args: Passed to :func:`~.resolve_elements` for normalization and
            resolution of inputs.
        kwargs: Passed to :func:`~.resolve_elements` for normalization and
            resolution of inputs.
    """
    return ElementHandler.from_inputs(*args, **kwargs)
