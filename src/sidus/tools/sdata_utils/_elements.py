"""
Defines Element Specification classes and related utilities for parsing.
"""

from collections.abc import Mapping
from dataclasses import MISSING, dataclass, field, fields
from enum import Enum
from typing import Any, Self, Mapping as MappingType, Sequence

from anndata import AnnData
from geopandas import GeoDataFrame

from sidus.tools.sdata_utils._utils import (
    _get_table_value_key,
    _validate_coordinate_system_consistency,
    get_sidus_keys,
    BBox,
)
from sidus.tools._utils import _is_seq


class DataElementType(str, Enum):
    """Types of spatialdata elements."""

    IMAGES = "images"
    LABELS = "labels"
    SHAPES = "shapes"
    POINTS = "points"
    TABLES = "tables"


def _field_default(f):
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

    key: str
    vals: Any = None
    layer_name: str | None = None
    var_column: str | None = None
    table_name: str | None = None
    dtype: str | None = None
    instance_key: str | tuple[str, str] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __init__(self, key: str, **kwargs: Any):
        #
        for f in fields(self):
            setattr(self, f.name, _field_default(f))
        #
        remaining = dict(kwargs or {})
        valid_fields = {f.name for f in fields(self)}
        self.key = key
        vals = self._get_vals(remaining, key)
        self.vals = vals
        #
        for _id in list(remaining):
            if _id in valid_fields:
                setattr(self, _id, remaining.pop(_id))
        #
        self.extra.update(remaining)

    def __str__(self) -> str:
        o = "TargetSpec:\n"
        for fld, value in self.to_dict().items():
            if value is not None:
                o += f"\t{fld}={value!r},\n"
        return o

    @classmethod
    def from_value(
        cls,
        key: str,
        value: Any,
        *,
        vals_key: str = "vals",
    ) -> Self:
        """
        Build :class:`~.TargetSpec` from scalar, sequence, mapping, or ``None``

        Args:
            key: Canonical target key to resolve.
            value: Input value describing target filtering behavior.
            vals_key: Mapping key name that stores explicit target values.

        Returns:
            Normalized :class:`~.TargetSpec` instance.

        Raises:
            ValueError: If both ``vals_key`` and ``key`` aliases are provided
                with conflicting values.
        """
        if isinstance(value, cls):
            if value.key == key:
                return value
            raise ValueError(
                f"Received {cls.__name__} with key {value.key!r} but expected "
                f"key {key!r}."
            )

        if value is None:
            return cls(key=key, vals=None)

        if isinstance(value, Mapping):
            value = dict(value)
            #
            vals = cls._get_vals(value, key, vals_key=vals_key)
            #
            known = {
                "vals": vals,
                "layer_name": value.pop("layer_name", None),
                "var_column": value.pop("var_column", None),
                "table_name": value.pop("table_name", None),
            }

            return cls(key=key, **known, extra=value)

        if _is_seq(value):
            return cls(key=key, vals=list(value))

        return cls(key=key, vals=value)

    @staticmethod
    def _get_vals(
        value: dict[str, Any], key: str, vals_key: str = "vals"
    ) -> Any:
        """
        Get the explicit target values for this spec.

        This is a helper to resolve the actual target values when aliases are
        used in the input spec.
        """
        has_vals_key = vals_key in value
        has_key_alias = key in value
        #
        if has_vals_key and has_key_alias:
            if value[vals_key] != value[key]:
                raise ValueError(
                    f"Target spec for {key!r} received both "
                    f"{vals_key!r} and key alias {key!r} with different "
                    "values."
                )

            vals = value.pop(vals_key)
            value.pop(key)
            return vals
        if has_vals_key:
            return value.pop(vals_key)
        if has_key_alias:
            return value.pop(key)
        return None

    def to_dict(self, *, vals_key: str = "vals") -> dict[str, Any]:
        """
        Convert this spec to a plain dictionary representation.
        """
        out = {
            "key": self.key,
            vals_key: self.vals,
            "layer_name": self.layer_name,
            "var_column": self.var_column,
            "table_name": self.table_name,
        }

        out = {k: v for k, v in out.items() if v is not None}
        out.update(self.extra)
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
class BaseElementSpec:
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
        # initialize every dataclass field with its default.
        for f in fields(self):
            setattr(self, f.name, _field_default(f))

        self.name = name
        self.element_id = element_id
        self.element_type = element_type
        self.sampleid = sampleid

        # Combine unresolved kwargs with explicit constructor values.
        remaining = dict(kwargs or {})
        valid_fields = {f.name for f in fields(self)}
        #
        for key in list(remaining):
            if key in valid_fields:
                setattr(self, key, remaining.pop(key))
            elif f"_{key}" in valid_fields:
                setattr(self, key, remaining.pop(key))
        #
        self.kwargs = remaining

    @classmethod
    def from_request(
        cls,
        element_id: str,
        element_type: DataElementType,
        request: ElementRequest,
        **kwargs: MappingType[str, Any],
    ) -> Self:
        """
        Construct an ElementSpec from a resolved element ID and type.
        """
        return cls(
            name=request.name,
            element_id=element_id,
            element_type=element_type,
            sampleid=request.sampleid,
            **kwargs,
        )


@dataclass(init=False)
class SpatialElementSpec(BaseElementSpec):
    """
    Spec for spatially-resolved elements with common spatial context args.
    """

    _bbox: (
        BBox
        | dict[str, float | tuple[float, float]]
        | tuple[float, float, float, float]
        | tuple[float, float, float, float, float, float]
        | None
    ) = field(default=None, repr=False)
    coordinate_system: str | bool | None = None

    @property
    def bbox(self) -> BBox | None:
        """Get the bounding box for this element spec."""
        return self._bbox

    @bbox.setter
    def bbox(
        self,
        value: (
            BBox
            | dict[str, float | tuple[float, float]]
            | tuple[float, float, float, float]
            | tuple[float, float, float, float, float, float]
            | None
        ),
    ) -> None:
        self._bbox = BBox.from_input(value)


@dataclass(init=False)
class RasterElementSpec(SpatialElementSpec):
    """Specification for raster-based elements."""

    scale: int | str | None = None


@dataclass(init=False)
class ImagesSpec(RasterElementSpec):
    """Specification for image-based elements."""

    channel: str | int | Sequence[str | int] | None = None


@dataclass(init=False)
class LabelsSpec(RasterElementSpec):
    """Specification for label-based elements."""


@dataclass(init=False)
class ShapesSpec(SpatialElementSpec):
    """Specification for shape-based elements."""

    column: MappingType[str, TargetSpec] | None = None
    groups: MappingType[str, TargetSpec] | None = None
    table_name: str | None = None
    instance_key: str | None = None
    shape: GeoDataFrame | None = None


@dataclass(init=False)
class PointsSpec(SpatialElementSpec):
    """Specification for point-based elements."""

    column: MappingType[str, TargetSpec] | None = None
    groups: MappingType[str, TargetSpec] | None = None
    table_name: str | None = None
    instance_key: str | tuple[str, str] | None = None


@dataclass(init=False)
class TablesSpec(BaseElementSpec):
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
    "images": ImagesSpec,
    "labels": LabelsSpec,
    "shapes": ShapesSpec,
    "points": PointsSpec,
    "tables": TablesSpec,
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
    )
    _bbox: (
        BBox
        | dict[str, float | tuple[float, float]]
        | tuple[float, float, float, float]
        | tuple[float, float, float, float, float, float]
        | None
    ) = field(init=False, default=None, repr=False)
    coordinate_system: str | bool | None = None
    scale: str | int | None = None
    bounds: (
        BBox
        | dict[str, float | tuple[float, float]]
        | tuple[float, float, float, float]
        | tuple[float, float, float, float, float, float]
        | None
    ) = None

    @classmethod
    def from_resolved_elements(
        cls,
        sdata,
        elements: Sequence[BaseElementSpec],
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
            e.element_id for e in elements if e.element_type != "tables"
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

    @property
    def bbox(self) -> BBox | None:
        """Get the bounding box for this element spec."""
        return self._bbox

    @bbox.setter
    def bbox(
        self,
        value: (
            BBox
            | dict[str, float | tuple[float, float]]
            | tuple[float, float, float, float]
            | tuple[float, float, float, float, float, float]
            | None
        ),
    ) -> None:
        self._bbox = BBox.from_input(value)
