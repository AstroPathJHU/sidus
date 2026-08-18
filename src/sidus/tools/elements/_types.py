"""Common base types for the elements module."""

from collections.abc import Sequence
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
from sidus.utils._spatial import _validate_transform_attrs


class ConfigurationSource(IntEnum):
    """Configuration level specifications for requests.

    These are used to determine how requests are merged and resolved.
    The precedence from highest to lowest is sample-element request,
    sample-base config, element-wise request, then global base config.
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
            element_type: One element type, a list of element types, or
                ``None`` to allow all element types.
            none_as_all: Whether ``None`` should be interpreted as all
                element types.
            as_list: Whether a single element type should be returned as
                a list of one element or as a single value.

        Returns:
            A single element type, a list of element types, or ``None`` when
            ``element_type`` is ``None`` and ``none_as_all`` is ``False``.
        """
        #
        if element_type is None:
            return list(cls) if none_as_all else None
        if isinstance(element_type, str | DataElementType):
            return [cls(element_type)] if as_list else cls(element_type)
        if isinstance(element_type, Sequence):
            _types = [cls(et) for et in element_type]
            if not as_list and len(_types) > 1:
                return None
            return _types if as_list or len(_types) > 1 else _types[0]
        raise ElementTypeError(element_type)

    @classmethod
    def from_data(
        cls, data: Any, *, coordinate_system: str | bool | None = None
    ) -> Self | None:
        """Return the element type for a direct spatial element object.

        The element is first validated for a coordinate system. In brief
        the a string or ``None`` can be passed to validate either having
        a specific coordinate system or having one at all. In either case,
        if not present a coodinate system is added and set to ``Identity``
        ("global" is used as the fallback key for ``None``).

        A coordinate system of ``bool`` type is passed here as ``None`` so
        that the element is still validated for a transform attribute and
        spatial data compatibility. Later it encoded whether or not to
        validate the coordinate system across selected elements.
        """
        if isinstance(data, ElementType):
            if isinstance(coordinate_system, bool):
                coordinate_system = None
            _validate_transform_attrs(data, coordinate_system=coordinate_system)
            return cls(_MODEL_TO_ELEMENT_TYPE[get_model(data)])
        return None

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
            element_type: The element type or list of element types to check
                against, which may be a string, enum, or list of either.
            none_as_all: Whether ``None`` should be interpreted as all
                element types, in this case either ``value`` or
                ``element_type`` being ``None`` will return ``True``.
        """
        element_type = DataElementType.parse(element_type, none_as_all=True)
        if none_as_all:
            return value is None or value in element_type
        return value is not None and value in element_type

    @staticmethod
    def validate_type(
        value: str | Self | None,
        element_type: str | Self | list[str | Self] | None = None,
        *,
        none_as_all: bool = True,
    ) -> None:
        """Validate that this element type matches another.

        Args:
            value: The element type to check, which may be a string or enum.
            element_type: The element type or list of element types to check
                against, which may be a string, enum, or list of either.
            none_as_all: Whether ``None`` should be interpreted as all
                element types, in this case either ``value`` or
                ``element_type`` being ``None`` will pass.

        Raises:
            ElementTypeError: If the element type does not match the
                expected type(s).
        """
        if not DataElementType.is_type(value, element_type, none_as_all=none_as_all):
            raise ElementTypeError(element_type, element=value)

    @staticmethod
    def is_data_element_type(
        data: Any,
        element_type: str | Self | list[str | Self] | None = None,
        *,
        coordinate_system: str | bool | None = None,
        validate: bool = False,
    ) -> bool:
        """Check if this direct data object matches a given element type.

        Args:
            data: The direct data object to check, which may be a spatial
                element or table.
            element_type: The element type or list of element types to check
                against, which may be a string, enum, or list of either.
            coordinate_system: An optional coordinate system to validate
                against.
            validate: Whether to raise an exception if they do not match
                or return ``False``.
        """
        _type = DataElementType.from_data(data, coordinate_system=coordinate_system)
        if _type is None:
            return False
        if validate:
            DataElementType.validate_type(_type, element_type)
        return DataElementType.is_type(_type, element_type)
