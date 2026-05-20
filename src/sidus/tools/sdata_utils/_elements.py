"""
Defines Element Specification classes and related utilities for parsing.
"""

from dataclasses import MISSING, dataclass, field, fields, Field
from enum import Enum
from typing import Any, Self, Callable, Mapping as MappingType, Sequence

from anndata import AnnData

from sidus.tools.sdata_utils._utils import (
    _get_table_value_key,
    _validate_coordinate_system_consistency,
    get_sidus_keys,
    BBox,
)


class DataElementType(str, Enum):
    """Types of spatialdata elements."""

    IMAGES = "images"
    LABELS = "labels"
    SHAPES = "shapes"
    POINTS = "points"
    TABLES = "tables"


def _field_default(f: Field) -> Any:
    """
    Helper to get the default value of a dataclass field.

    This handles both default values and default factories.

    Args:
        f: The dataclass field to get the default value for.
    """
    if f.default is not MISSING:
        return f.default

    if f.default_factory is not MISSING:
        return f.default_factory()

    return None


@dataclass
class TargetSpec:
    """
    Represent one normalized target-selection specification.

    The outer mapping key corresponds to the requested table key (for example
    a column/group key). This object stores how that key should be resolved,
    including optional table context and lookup modifiers.
    """

    vals_key: str = field(default="vals", init=False, repr=False)

    key: str
    vals: Any = None
    layer_name: str | None = None
    var_column: str | None = None
    table_name: str | None = None
    dtype: str | None = None
    instance_key: str | tuple[str, str] | None = None
    kwargs: dict[str, Any] = field(default_factory=dict)

    def __init__(self, key: str, **kwargs: Any) -> None:
        #
        kwargs = dict(kwargs)
        self.key = key
        #
        for f in fields(self):
            if f.name in {"vals_key", "key", "vals"}:
                continue
            if f.name in kwargs:
                setattr(self, f.name, kwargs.pop(f.name))
            else:
                setattr(self, f.name, _field_default(f))
        #
        self.kwargs.update(kwargs)
        self.vals = self._get_vals(key)

    def __str__(self) -> str:
        o = "TargetSpec:\n"
        for fld, value in self.to_dict().items():
            if value is not None:
                o += f"\t{fld}={value!r},\n"
        return o

    def _get_vals(self, key: str) -> Any:
        """
        Get the explicit target values for this spec.

        This is a helper to resolve the actual target values when aliases are
        used in the input spec.
        """
        has_vals_key = self.vals_key in self.kwargs
        has_key_alias = key in self.kwargs
        #
        if has_vals_key and has_key_alias:
            if self.kwargs[self.vals_key] != self.kwargs[key]:
                raise ValueError(
                    f"Target spec for {key!r} received both {self.vals_key!r} "
                    f"and key alias {key!r} with different values."
                )

            vals = self.kwargs.pop(self.vals_key)
            self.kwargs.pop(key)
            return vals
        if has_vals_key:
            return self.kwargs.pop(self.vals_key)
        if has_key_alias:
            return self.kwargs.pop(key)
        return None

    def to_dict(self) -> dict[str, Any]:
        """
        Convert this spec to a plain dictionary representation.
        """
        out = {
            "key": self.key,
            self.vals_key: self.vals,
            "layer_name": self.layer_name,
            "var_column": self.var_column,
            "table_name": self.table_name,
        }

        out = {k: v for k, v in out.items() if v is not None}
        out.update(self.kwargs)
        return out

    def validate_dtype(self, table: AnnData) -> bool:
        """
        Validate that the resolved data key has an appropriate dtype passed
        """
        if self.dtype is None:
            return True
        keys = get_sidus_keys(table)
        if self.dtype != keys[0]:
            return False
        return True

    def get_table_target_keys(
        self, element_id: str, table: AnnData, strict: bool = False
    ) -> str | None:
        """
        Resolve the likely data key in ``table`` represented by this spec.
        """
        if self.table_name is not None and self.table_name != element_id:
            return None
        if not self.validate_dtype(table):
            return None
        return _get_table_value_key(table, self.key, self.var_column, strict)


@dataclass
class ElementRequest:
    """
    Type-agnostic request created from user input before sdata lookup.

    Args:
        name: User-facing alias or request name.
        element_id: Raw requested element selector, which may be a name,
            alias, or partial key.
        element_type: Optional element type hint, which may be used for
            disambiguation during resolution.
        sampleid: Optional sample ID this request applies to. Requests without
            a sample ID apply to all samples.
        kwargs: Additional unresolved kwargs that may be used for resolution or
            validation or passed through to the data handlers.
    """

    name: str | None = None
    element_id: str | None = None
    element_type: DataElementType | None = None
    sampleid: str | None = None
    kwargs: dict[str, Any] = field(default_factory=dict)

    def applies_to_sample(self, sampleid: str | None) -> bool:
        """
        Check if this request applies to a given sample ID.

        Global requests without sampleid apply to all samples.
        Requests with sampleid apply only to the matching sample.
        """
        if self.sampleid is None:
            return True
        if sampleid is None:
            return False
        return str(self.sampleid) == str(sampleid)

    def merge(
        self,
        other: Self,
        *,
        name: str | None = None,
        sampleid: str | None = None,
    ) -> Self:
        """
        Merge two requests. ``other`` takes precedence.
        """
        request = ElementRequest(
            name=name or other.name or self.name,
            element_id=other.element_id or self.element_id,
            element_type=other.element_type or self.element_type,
            sampleid=other.sampleid or self.sampleid or sampleid,
            kwargs={**self.kwargs, **other.kwargs},
        )

        if sampleid is not None and request.sampleid is not None:
            if str(request.sampleid) != str(sampleid):
                raise ValueError(
                    f"Element request {name!r} is being resolved under sample "
                    f"{sampleid!r}, but requested sampleid "
                    f"{request.sampleid!r}."
                )

        return request


@dataclass(init=False)
class BaseElement:
    """
    Resolved typed element spec.

    element_id is the actual resolved sdata key.
    requested_element_id preserves the original requested selector.
    """

    name: str
    element_id: str
    element_type: DataElementType
    sampleid: str | None = None
    kwargs: dict[str, Any] = field(default_factory=dict)

    def __init__(
        self,
        name: str,
        element_id: str,
        element_type: DataElementType,
        sampleid: str | None = None,
        **kwargs: Any,
    ):
        """
        Initialize a typed element spec.

        Recognized dataclass fields are assigned directly. Unrecognized values
        are stored in ``self.kwargs``.

        Values passed explicitly as keyword arguments override values present
        in the ``kwargs`` mapping.
        """
        #
        self.name = name
        self.element_id = element_id
        self.element_type = element_type
        self.sampleid = sampleid
        #
        kwargs = dict(kwargs or {})
        #
        for f in fields(self):
            if f.name in {"name", "element_id", "element_type", "sampleid"}:
                continue
            if f.name in kwargs:
                setattr(self, f.name, kwargs.pop(f.name))
            else:
                setattr(self, f.name, _field_default(f))
        #
        self.kwargs.update(kwargs)
        self._validate()

    @classmethod
    def from_request(
        cls,
        element_id: str,
        element_type: DataElementType,
        request: ElementRequest,
        **kwargs: MappingType[str, Any],
    ) -> Self:
        """
        Construct an element from a resolved element ID and type.
        """
        return cls(
            name=request.name,
            element_id=element_id,
            element_type=element_type,
            sampleid=request.sampleid,
            **kwargs,
        )

    def _validate(self) -> None:
        """
        Validate that this element spec has the required fields for its type.
        """
        if self.element_type not in DataElementType:
            raise ValueError(
                f"Invalid element type {self.element_type!r} for element "
                f"{self.name!r} with ID {self.element_id!r}."
            )


@dataclass(init=False)
class SpatialElement(BaseElement):
    """
    Spec for spatially-resolved elements with common spatial context args.
    """

    bbox: (
        BBox
        | dict[str, float | tuple[float, float]]
        | tuple[float, float, float, float]
        | tuple[float, float, float, float, float, float]
        | None
    ) = None
    coordinate_system: str | bool | None = None

    def _validate(self) -> None:
        super()._validate()
        if self.element_type == DataElementType.TABLES:
            raise ValueError(
                f"Spatial element {self.name!r} has invalid type "
                f"{self.element_type!r}. Cannot be "
                f"{DataElementType.TABLES!r}."
            )
        self.bbox = BBox.from_input(self.bbox)


@dataclass(init=False)
class RasterElement(SpatialElement):
    """Specification for raster-based elements."""

    scale: int | str | None = None


@dataclass(init=False)
class ImagesElement(RasterElement):
    """Specification for image-based elements."""

    channels: str | int | Sequence[str | int] | None = None


@dataclass(init=False)
class LabelsElement(RasterElement):
    """Specification for label-based elements."""


@dataclass(init=False)
class ShapesElement(SpatialElement):
    """Specification for shape-based elements."""

    column: MappingType[str, TargetSpec] | None = None
    groups: MappingType[str, TargetSpec] | None = None
    table_name: str | None = None
    instance_key: str | None = None


@dataclass(init=False)
class PointsElement(SpatialElement):
    """Specification for point-based elements."""

    column: MappingType[str, TargetSpec] | None = None
    groups: MappingType[str, TargetSpec] | None = None
    table_name: str | None = None
    instance_key: str | tuple[str, str] | None = None


@dataclass(init=False)
class TablesElement(BaseElement):
    """Specification for table-based elements."""

    column: MappingType[str, TargetSpec] | None = None
    groups: MappingType[str, TargetSpec] | None = None
    layer_name: str | None = None
    dtype: str | None = None

    def validate_dtype(self, table: AnnData) -> None:
        """
        Validate that the resolved data key has an appropriate dtype passed
        """
        if self.dtype is None:
            return True
        keys = get_sidus_keys(table)
        if self.dtype != keys[0]:
            return False
        return True


ELEMENT_SPEC_CLASSES = {
    DataElementType.IMAGES: ImagesElement,
    DataElementType.LABELS: LabelsElement,
    DataElementType.SHAPES: ShapesElement,
    DataElementType.POINTS: PointsElement,
    DataElementType.TABLES: TablesElement,
}


@dataclass
class SpatialContext:
    """
    Final shared/default spatial context after element resolution.

    Element-specific overrides should live on the spec. Shared defaults live
    here.
    """

    bbox: (
        BBox
        | dict[str, float | tuple[float, float]]
        | tuple[float, float, float, float]
        | tuple[float, float, float, float, float, float]
        | None
    ) = None
    coordinate_system: str | bool | None = None
    scale: str | int | None = None
    bounds: (
        BBox
        | dict[str, float | tuple[float, float]]
        | tuple[float, float, float, float]
        | tuple[float, float, float, float, float, float]
        | None
    ) = None

    def __post_init__(self) -> None:
        self.bbox = BBox.from_input(self.bbox)
        self.bounds = BBox.from_input(self.bounds)

    @classmethod
    def from_resolved_elements(
        cls,
        sdata,
        elements: Sequence[BaseElement],
        context: Self,
    ) -> Self:
        """
        Finalize shared context after elements are resolved.

        Args:
            sdata: The SpatialData instance containing selected elements.
            elements: A sequence of resolved element specifications.
            context: The context request containing resolution parameters.

        Returns:
            A resolved resolution context.
        """
        element_ids = [
            e.element_id
            for e in elements
            if e.element_type != DataElementType.TABLES
        ]

        if context.coordinate_system is False or len(elements) == 0:
            cs = None
        else:
            coordinate_system = context.coordinate_system
            cs = _validate_coordinate_system_consistency(
                sdata,
                elements=element_ids,
                coordinate_system=context.coordinate_system,
            )
        coordinate_system = cs[0] if isinstance(cs, list) else cs
        return cls(
            bbox=context.bbox,
            coordinate_system=coordinate_system,
            scale=context.scale,
            bounds=None,
        )


class UpdateScope(str, Enum):
    """Default source for a property to be updated or returned from."""

    ELEMENT = "element"
    CONTEXT = "context"
    BOTH = "both"


@dataclass(frozen=True)
class ElementProperty:
    """Resolution, validation, update, and caching rule for a property."""

    name: str
    update_scope: UpdateScope
    parser: Callable[[Any], Any] | None = None


ELEMENT_PROPERTY_REGISTRY = {
    "bbox": ElementProperty(
        name="bbox",
        update_scope=UpdateScope.ELEMENT,
        parser=BBox.from_input,
    ),
    "coordinate_system": ElementProperty(
        name="coordinate_system",
        update_scope=UpdateScope.CONTEXT,
        parser=lambda x: x,
    ),
    "scale": ElementProperty(
        name="scale",
        update_scope=UpdateScope.ELEMENT,
        parser=lambda x: x,
    ),
}
