"""Common base types for the elements module."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Self

from spatialdata.models import (
    Image2DModel,
    Labels2DModel,
    PointsModel,
    ShapesModel,
    TableModel,
    get_model,
)

from sidus.logging.exceptions import ElementTypeError
from sidus.shared._enums import BaseStrEnum
from sidus.shared._types import ElementType
from sidus.utils._spatial import BBox


class ConfigurationSource(IntEnum):
    """Configuration level specifications for requests.

    These are used to determine how requests are merged and resolved.
    The precedence from highest to lowest is sample-element query,
    sample-base config, element-wise query, then global base config.
    """

    SAMPLE_ELEMENT = 0
    SAMPLE_BASE = 1
    ELEMENT = 2
    GLOBAL_BASE = 3


_MODEL_TO_ELEMENT_TYPE = {
    Image2DModel: "images",
    Labels2DModel: "labels",
    ShapesModel: "shapes",
    PointsModel: "points",
    TableModel: "tables",
}


class DataElementType(BaseStrEnum):
    """Elements supported by :class:`~spatialdata.SpatialData`."""

    IMAGES = "images"
    LABELS = "labels"
    SHAPES = "shapes"
    POINTS = "points"
    TABLES = "tables"

    @classmethod
    def spatial(cls) -> tuple[Self, ...]:
        """Return the spatial element types."""
        return (cls.IMAGES, cls.LABELS, cls.SHAPES, cls.POINTS)

    @classmethod
    def parse(
        cls,
        element_type: str | Self | Sequence[str | Self] | None,
        *,
        none_as_all: bool = False,
        as_list: bool = True,
    ) -> Self | list[Self] | None:
        """Parse an element type or list of element types to enum or a list of.

        Args:
            element_type: One element type, a list of element types, or ``None`` to allow all
                element types or no element types depending on ``none_as_all``.
            none_as_all: Whether ``None`` should be interpreted as all element types.
            as_list: Whether a single element type should be returned as a list of one element
                or as a single value.

        Returns:
            A single element type, a list of element types, or ``None`` when ``element_type`` is
            ``None`` and ``none_as_all`` is ``False``.
        """
        match element_type:
            case None:
                return list(cls) if none_as_all else None
            case str() | DataElementType():
                return [cls(element_type)] if as_list else cls(element_type)
            case Sequence():
                _types = [cls(et) for et in element_type]
                if not as_list and len(_types) > 1:
                    return None
                return _types if as_list or len(_types) > 1 else _types[0]
        raise ElementTypeError(element_type)

    @staticmethod
    def is_type(
        value: str | Self | None,
        element_type: str | Self | list[str | Self] | None = None,
        *,
        none_as_all: bool = True,
    ) -> bool:
        """Check if this element type matches a given string or enum value.

        Args:
            value: The element type to check, which may be a string or enum.
            element_type: The element type or list of element types to check against, which
                may be a string, enum, or list of either.
            none_as_all: Whether ``None`` should be interpreted as all element types, in this
                case either ``value`` or ``element_type`` being ``None`` will return ``True``.
        """
        element_type = DataElementType.parse(element_type, none_as_all=True)
        if none_as_all:
            return value is None or value in element_type
        return value is not None and value in element_type

    @classmethod
    def from_data(
        cls, data: Any, element_type: str | Self | list[str | Self] | None = None
    ) -> Self | None:
        """Return the element type for a direct spatial element object."""
        if not isinstance(data, ElementType):
            return None
        value = cls(_MODEL_TO_ELEMENT_TYPE[get_model(data, validate=False)])
        if element_type is not None and not DataElementType.is_type(value, element_type):
            raise ElementTypeError(value, element_type, type(data).__name__)
        return value


class UpdateScope(BaseStrEnum):
    """Default source for a property to be updated or returned from."""

    ELEMENT = "element"
    CONTEXT = "context"
    BOTH = "both"


@dataclass(frozen=True)
class ElementProperty:
    """Resolution, validation, update, and caching rule for a property.

    ``element_types`` names the element types that own the property; a request of
    any other type cannot carry it.
    """

    name: str
    update_scope: UpdateScope
    element_types: tuple[DataElementType, ...]
    parser: Callable[[Any], Any] = field(default=lambda x: x)

    def parse_scope(self, update_scope: UpdateScope | None) -> UpdateScope:
        """Return the effective scope for this property."""
        return self.update_scope if update_scope is None else UpdateScope(update_scope)

    def in_scope(
        self, update_scope: UpdateScope | None = None, test_scope: UpdateScope | None = None
    ) -> bool:
        """Check if this property is in scope for the current update."""
        return self.parse_scope(update_scope) in (UpdateScope.BOTH, test_scope)

    def applies_to(self, element_type: DataElementType | None) -> bool:
        """Check if ``element_type`` owns this property; ``None`` applies to every type."""
        return element_type is None or element_type in self.element_types


ELEMENT_PROPERTY_REGISTRY: dict[str, ElementProperty] = {
    "bbox": ElementProperty(
        name="bbox",
        update_scope=UpdateScope.ELEMENT,
        element_types=DataElementType.spatial(),
        parser=BBox.from_input,
    ),
    "bounds": ElementProperty(
        name="bounds",
        update_scope=UpdateScope.BOTH,
        element_types=DataElementType.spatial(),
        parser=BBox.from_input,
    ),
    "coordinate_system": ElementProperty(
        name="coordinate_system",
        update_scope=UpdateScope.CONTEXT,
        element_types=DataElementType.spatial(),
    ),
    "scale": ElementProperty(
        name="scale",
        update_scope=UpdateScope.ELEMENT,
        element_types=(DataElementType.IMAGES, DataElementType.LABELS),
    ),
    "channels": ElementProperty(
        name="channels",
        update_scope=UpdateScope.ELEMENT,
        element_types=(DataElementType.IMAGES,),
    ),
    "use_autofluorescence": ElementProperty(
        name="use_autofluorescence",
        update_scope=UpdateScope.ELEMENT,
        element_types=(DataElementType.IMAGES,),
    ),
    "dtype": ElementProperty(
        name="dtype", update_scope=UpdateScope.ELEMENT, element_types=(DataElementType.TABLES,)
    ),
}
