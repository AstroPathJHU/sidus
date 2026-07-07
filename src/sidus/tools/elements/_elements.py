"""Element request and resolved element configuration classes."""

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, fields
from enum import StrEnum
from typing import Any, ClassVar, Self

import dask.dataframe as dd
from anndata import AnnData
from geopandas import GeoDataFrame
from spatialdata import SpatialData
from spatialdata.models import get_model
from spatialdata.transformations import Identity, get_transformation
from xarray import DataArray, DataTree

from sidus.shared._constants import SpatialDataCONST
from sidus.shared.utils._spatial import (
    BBox,
    _validate_coordinate_system_consistency,
)
from sidus.shared.utils._tables import get_sidus_keys
from sidus.shared.utils._utils import _parse_dataclass_fields
from sidus.tools.elements._query_config import (
    QueryConfig,
    QueryConfigNormalizer,
    QueryConfigSet,
)


class DataElementType(StrEnum):
    """Elements supported by :class:`~spatialdata.SpatialData`."""

    IMAGES = "images"
    LABELS = "labels"
    SHAPES = "shapes"
    POINTS = "points"
    TABLES = "tables"

    def __format__(self, format_spec: str) -> str:
        """Format element types with optional case conversion."""
        if format_spec == "lower":
            return self.value
        if format_spec == "upper":
            return self.value.upper()
        return str(self.value)

    @classmethod
    def _missing_(cls, value: str | Self) -> Self:
        """Resolve a string or enum member to an enum member."""
        value = value.upper() if isinstance(value, str) else value
        for member in cls:
            if value in (member.value, member) or type(value) is member:
                return member
        return None

    @classmethod
    def spatial(cls) -> tuple[Self, ...]:
        """Return the spatial element types."""
        return (cls.IMAGES, cls.LABELS, cls.SHAPES, cls.POINTS)

    @classmethod
    def from_data(cls, data: Any) -> Self | None:
        """Return the element type for a direct spatial element object."""
        if isinstance(
            data, AnnData | DataArray | DataTree | dd.DataFrame | GeoDataFrame
        ):
            return cls(SpatialDataCONST.MODEL_TO_ELEMENT_TYPE[get_model(data)])
        return None

    @classmethod
    def normalize_to_list(
        cls, element_type: str | Self | list[str | Self] | None
    ) -> list[Self] | None:
        """Normalize an element type or list of element types to a list.

        Args:
            element_type: One element type, a list of element types, or
                ``None`` to allow all element types.

        Returns:
            A list of normalized element types, or ``None`` when no filter is
            requested.
        """
        #
        if element_type is None:
            return None
        if isinstance(element_type, str | DataElementType):
            element_type = [element_type]
        if isinstance(element_type, list):
            return [DataElementType(et) for et in element_type]
        raise TypeError(
            f"Invalid element_type {element_type!r}. Must be a string, "
            "DataElementType, or list of DataElementTypes."
            f"Got type {type(element_type)!r}."
        )


@dataclass
class ElementRequest:
    """Type-agnostic request created from user input before sdata lookup.

    Requests carry unresolved user selectors before they are matched against a
    :class:`~spatialdata.SpatialData` container. String element-type inputs are
    normalized to :class:`~.DataElementType` during initialization, and extra
    keyword arguments are normalized into a :class:`~.QueryConfigNormalizer`.

    Args:
        name: User-facing alias or request name.
        element_id: Raw requested element selector, which may be a name,
            alias, or partial key.
        element_type: Optional element type hint, which may be used for
            disambiguation during resolution.
        sampleid: Optional sample ID this request applies to. Requests without
            a sample ID apply to all samples.
        direct: Whether this request came from a direct element object rather
            than an element key lookup in an existing container.
        kwargs: Additional unresolved kwargs that may be used for resolution or
            validation or passed through to the data handlers.
    """

    name: str | None = None
    element_id: str | None = None
    element_type: DataElementType | None = None
    sampleid: str | None = None
    direct: bool = False
    kwargs: dict[str, Any] | QueryConfigNormalizer = field(
        default_factory=QueryConfigNormalizer
    )

    def __post_init__(self) -> None:
        self.kwargs = QueryConfigNormalizer.from_fields(self.kwargs)
        if self.element_type is not None:
            self.element_type = DataElementType(self.element_type)

    @classmethod
    def from_inputs(
        cls,
        *,
        element_type: DataElementType | str | None = None,
        element_id: str | None = None,
        sampleid: str | None = None,
        name: str | None = None,
        request: Self | None = None,
        kwargs: Mapping[str, Any] | None = None,
    ) -> Self:
        """Create an explicit request from resolver-style keyword inputs.

        Args:
            element_type: Optional element type hint used for lookup
                disambiguation.
            element_id: Optional element selector or concrete key.
            sampleid: Optional sample scope. Nested sample mappings are not
                accepted by this direct constructor.
            name: Optional logical request alias.
            request: Existing request to return unchanged.
            kwargs: Additional element configuration to normalize.

        Returns:
            A normalized request, or ``request`` unchanged when provided.
        """
        if isinstance(sampleid, Mapping):
            raise TypeError(
                "`add_request` does not accept nested sample mappings. "
                "Use `ElementRequestNormalizer.normalize_inputs` or "
                "`resolve_elements` for nested parsing."
            )
        if request is not None:
            return request
        return cls(
            name=name,
            element_id=element_id,
            element_type=element_type,
            sampleid=sampleid,
            kwargs=dict(kwargs or {}),
        )

    @staticmethod
    def _normalize_default_element_type(
        default_element_type: (
            DataElementType | str | list[DataElementType] | list[str] | None
        ),
    ) -> DataElementType | str | None:
        """Return a default element type only when it is unambiguous."""
        if isinstance(default_element_type, list):
            if len(default_element_type) == 1:
                return default_element_type[0]
            return None
        return default_element_type

    @classmethod
    def _from_mapping(
        cls,
        value: Mapping[str, Any],
        element_type: DataElementType | str | None,
        sampleid: str | None,
        key: str | None,
        default_element_type: DataElementType | str | None,
    ) -> Self:
        """Parse mapping-style element request input."""
        value = dict(value)
        parsed_element_type = value.pop("element_type", element_type)
        return cls(
            name=value.pop("name", key),
            element_id=value.pop("element_id", key),
            element_type=parsed_element_type or default_element_type,
            sampleid=value.pop("sampleid", sampleid),
            kwargs=value,
        )

    @classmethod
    def _from_request(
        cls,
        value: Self,
        element_type: DataElementType | str | None,
        sampleid: str | None,
        default_element_type: DataElementType | str | None,
    ) -> Self:
        """Parse an existing request with provided fallback context."""
        parsed_element_type = (
            element_type if value.element_type is None else value.element_type
        )
        parsed_sampleid = sampleid if value.sampleid is None else value.sampleid
        return cls(
            name=value.name,
            element_id=value.element_id,
            element_type=parsed_element_type or default_element_type,
            sampleid=parsed_sampleid,
            kwargs=value.kwargs,
            direct=value.direct,
        )

    @classmethod
    def _from_none(
        cls,
        element_type: DataElementType | str | None,
        sampleid: str | None,
        key: str | None,
    ) -> Self:
        """Parse a missing request value."""
        return cls(
            name=key,
            element_id=key if sampleid is None else None,
            element_type=element_type,
            sampleid=sampleid,
        )

    @classmethod
    def _from_scalar(
        cls,
        value: str | int,
        element_type: DataElementType | str | None,
        sampleid: str | None,
        key: str | None,
        *,
        as_mapping: bool = True,
    ) -> Self:
        """Parse a scalar element selector."""
        return cls(
            name=key if as_mapping else str(value),
            element_id=str(value),
            element_type=element_type,
            sampleid=sampleid,
        )

    @classmethod
    def parse(
        cls,
        value: Any | None,
        element_type: DataElementType | str | None = None,
        sampleid: str | int | None = None,
        key: str | int | None = None,
        *,
        default_element_type: (
            DataElementType | str | list[DataElementType] | list[str] | None
        ) = None,
        as_mapping: bool = True,
    ) -> Self:
        """Parse one non-direct named config into a request.

        Args:
            value: Mapping, scalar selector, existing request, or ``None``.
            element_type: Optional element type from the surrounding context.
            sampleid: Optional sample scope from the surrounding context.
            key: Mapping key or sequence index associated with ``value``.
            default_element_type: Default type used only when it is
                unambiguous and no explicit type is provided.
            as_mapping: Whether scalar values should use ``key`` as their
                logical request name. Sequence-style parsing sets this to
                ``False`` so the scalar selector is also the name.

        Returns:
            A normalized element request.
        """
        key = str(key) if key is not None else None
        sampleid = str(sampleid) if sampleid is not None else None
        default_element_type = cls._normalize_default_element_type(
            default_element_type
        )
        #
        if isinstance(value, Mapping):
            return cls._from_mapping(
                value, element_type, sampleid, key, default_element_type
            )
        #
        if isinstance(value, cls):
            return cls._from_request(
                value, element_type, sampleid, default_element_type
            )
        #
        parsed_element_type = element_type or default_element_type
        if value is None:
            return cls._from_none(parsed_element_type, sampleid, key)
        #
        if isinstance(value, str | int):
            return cls._from_scalar(
                value,
                parsed_element_type,
                sampleid,
                key,
                as_mapping=as_mapping,
            )
        #
        raise TypeError(
            f"`{element_type}` values must be mappings, str, int, "
            f"direct elements, or None; got {type(value).__name__} "
            f"for key {key!r}."
        )

    def applies_to_sample(self, sampleid: str | None) -> bool:
        """Check if this request applies to a given sample ID.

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
        other: Self | None,
        *,
        name: str | None = None,
        sampleid: str | None = None,
    ) -> Self:
        """Merge two requests into one lookup request.

        ``other`` takes precedence for selector fields and query config values.
        The optional ``sampleid`` argument represents the active resolution
        scope and is validated against the merged request.
        """
        if other is None:
            other = ElementRequest()
        #
        request = ElementRequest(
            name=name or other.name or self.name,
            element_id=other.element_id or self.element_id,
            element_type=other.element_type or self.element_type,
            sampleid=other.sampleid or self.sampleid or sampleid,
            direct=self.direct or other.direct,
            kwargs=self.kwargs.merge(other.kwargs),
        )

        if (
            sampleid is not None
            and request.sampleid is not None
            and str(request.sampleid) != str(sampleid)
        ):
            raise ValueError(
                f"Element request {name!r} is being resolved under sample "
                f"{sampleid!r}, but requested sampleid "
                f"{request.sampleid!r}."
            )

        return request


def element(
    element_type: DataElementType | str,
    element_id: str | None = None,
    sampleid: str | None = None,
    name: str | None = None,
    **kwargs,
) -> ElementRequest:
    """Create an :class:`~.ElementRequest` for a SpatialData element.

    This convenience helper supports spatial elements and tables. Additional
    keyword arguments are stored on the request and normalized by
    :class:`~.QueryConfigNormalizer` for downstream resolution.

    Args:
        element_type: Element collection to resolve, such as ``"images"`` or
            ``"tables"``.
        element_id: Optional concrete key, suffix, or selector to resolve.
        sampleid: Optional sample scope for the request.
        name: Optional logical alias used when merging sample and element
            requests.
        **kwargs: Additional keyword arguments to include in the request.

    Returns:
        A normalized element request.
    """
    return ElementRequest.from_inputs(
        element_type=element_type,
        element_id=element_id,
        sampleid=sampleid,
        name=name,
        kwargs=kwargs,
    )


def images(
    element_id: str | None = None,
    sampleid: str | None = None,
    name: str | None = None,
    **kwargs,
) -> ElementRequest:
    """Create an :class:`~.ElementRequest` for image elements."""
    return element(DataElementType.IMAGES, element_id, sampleid, name, **kwargs)


def shapes(
    element_id: str | None = None,
    sampleid: str | None = None,
    name: str | None = None,
    **kwargs,
) -> ElementRequest:
    """Create an :class:`~.ElementRequest` for shape elements."""
    return element(DataElementType.SHAPES, element_id, sampleid, name, **kwargs)


def points(
    element_id: str | None = None,
    sampleid: str | None = None,
    name: str | None = None,
    **kwargs,
) -> ElementRequest:
    """Create an :class:`~.ElementRequest` for points elements."""
    return element(DataElementType.POINTS, element_id, sampleid, name, **kwargs)


def labels(
    element_id: str | None = None,
    sampleid: str | None = None,
    name: str | None = None,
    **kwargs,
) -> ElementRequest:
    """Create an :class:`~.ElementRequest` for label elements."""
    return element(DataElementType.LABELS, element_id, sampleid, name, **kwargs)


def tables(
    element_id: str | None = None,
    sampleid: str | None = None,
    name: str | None = None,
    **kwargs,
) -> ElementRequest:
    """Create an :class:`~.ElementRequest` for table elements."""
    return element(DataElementType.TABLES, element_id, sampleid, name, **kwargs)


class UpdateScope(StrEnum):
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


ELEMENT_PROPERTY_REGISTRY: dict[str, ElementProperty] = {
    "bbox": ElementProperty(
        name="bbox",
        update_scope=UpdateScope.ELEMENT,
        parser=BBox.from_input,
    ),
    "bounds": ElementProperty(
        name="bounds",
        update_scope=UpdateScope.BOTH,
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


@dataclass(repr=False)
class BaseElement:
    """Resolved typed element config.

    Resolved elements contain concrete keys into a
    :class:`~spatialdata.SpatialData` object plus element-specific
    configuration that downstream handlers use for selection,
    filtering, plotting, or table annotation. Subclasses register
    themselves by :class:`~.DataElementType`.

    Args:
        name: Optional user-facing alias or logical layer name.
        element_id: Concrete key resolved in the
            :class:`~spatialdata.SpatialData` container.
        sampleid: Optional sample ID associated with the element.
        kwargs: Additional element-specific configuration not represented by
            typed dataclass fields.
    """

    element_type: ClassVar[DataElementType]
    _repr_skip: ClassVar[set[str]] = {
        "element_id",
        "sampleid",
        "name",
        "kwargs",
        "element_type",
    }
    registry: ClassVar[dict[DataElementType, type[Self]]] = {}

    name: str | None
    element_id: str
    sampleid: str | None = None
    kwargs: dict[str, Any] = field(default_factory=dict)

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)

        kind = getattr(cls, "element_type", None)
        if kind is None:
            return

        if kind in BaseElement.registry:
            raise ValueError(f"Duplicate class registered for kind {kind!r}")

        BaseElement.registry[kind] = cls

    @classmethod
    def matches(cls, kind: DataElementType | str) -> bool:
        """Check if this element class matches a given element type."""
        return cls.element_type == DataElementType(kind)

    @classmethod
    def from_request(
        cls,
        element_id: str,
        element_type: DataElementType | str,
        request: ElementRequest,
        **kwargs,
    ) -> Self:
        """Construct an element from a resolved element ID and type.

        Args:
            element_id: Concrete key resolved in the SpatialData container.
            element_type: Element collection used to select the registered
                element config class.
            request: Request whose alias and sample scope should be preserved.
            **kwargs: Element-specific configuration values.
        """
        fld_kwargs = _parse_dataclass_fields(
            cls.registry[DataElementType(element_type)], kwargs
        )
        return cls.registry[DataElementType(element_type)](
            name=request.name,
            element_id=element_id,
            sampleid=request.sampleid,
            **fld_kwargs,
        )

    @classmethod
    def from_inputs(
        cls, element_type: DataElementType | str | None = None, **kwargs
    ) -> Self:
        """Create an element config from user-style keyword inputs."""
        if element_type is not None:
            element_type = DataElementType(element_type)
            fld_kwargs = _parse_dataclass_fields(
                cls.registry[element_type], kwargs
            )
            return cls.registry[element_type](**fld_kwargs)
        #
        fld_kwargs = _parse_dataclass_fields(cls, kwargs)
        return cls(**fld_kwargs)

    @classmethod
    def config_fields(
        cls, element_type: DataElementType | str | None = None
    ) -> set[str]:
        """Return the set of field names for this element config."""
        if element_type is None:
            flds = fields(cls)
            skips = list(cls._repr_skip)
            return {f.name for f in flds if f.name not in skips}
        #
        return cls.registry[DataElementType(element_type)].config_fields()

    def _repr_pretty_(self, p, cycle) -> None:
        """Return a detailed string representation of this element."""
        #
        if cycle:
            p.text(f"{self.__class__.__name__}(...)")
            return
        #
        p.text(f"{self.__class__.__name__}:")
        #
        with p.indent(4):
            p.breakable()
            p.text(f"|- Keys: [id={self.element_id!r}")
            if self.sampleid is not None:
                p.text(f", sampleid={self.sampleid!r}")
            if self.name is not None:
                p.text(f", alias={self.name!r}")
            p.text("]")
        #
        with p.indent(4):
            p.breakable()
            p.text("|- Properties: [")
            _show = [
                f.name for f in fields(self) if f.name not in self._repr_skip
            ]
            for i, fld in enumerate(sorted(_show)):
                value = getattr(self, fld)
                if i:
                    p.text(", ")
                p.text(f"{fld}: {value!r}")
            p.text("]")
        #
        if self.kwargs:
            with p.indent(4):
                p.breakable()
                p.text("|- Keyword Arguments: [")
                for i, (key, value) in enumerate(self.kwargs.items()):
                    if i:
                        p.text(", ")
                    p.text(f"{key}: {value!r}")
                p.text("]")
        #
        if self._context:
            context = ", ".join(
                f"{k}: {getattr(self, k)!r}" for k in self._context
            )
            with p.indent(4):
                p.breakable()
                p.text(f"|- Spatial Context: [{context}]")

    @property
    def _context(self) -> set[str]:
        """Return the subset names of this element relevant for context."""
        context = {"coordinate_system", "bbox", "bounds"}
        return {k for k in context if hasattr(self, k)}

    @property
    def alias(self) -> str:
        """Return a stable logical layer identifier for this element."""
        return self.name or self.element_id

    def iter_fields(
        self,
        field_names: Sequence[str] | None = None,
        *,
        return_empty: bool = False,
    ) -> Iterator[tuple[str, Any]]:
        """Iterate over configured fields on this element.

        Args:
            field_names: Optional field names to inspect. If omitted, all
                config fields for this element type are considered.
            return_empty: If ``True``, yield empty values instead of non-empty
                values.
        """
        if field_names is None:
            field_names = BaseElement.config_fields(self.element_type)
        for name in field_names:
            if hasattr(self, name):
                value = getattr(self, name)
                if (return_empty and not value) or (not return_empty and value):
                    yield name, value


def _preferred_coordinate_system_from_list(
    sdata: SpatialData,
    element_ids: Sequence[str],
    coordinate_systems: str | Sequence[str] | None,
) -> str | list[str] | None:
    """Determine the preferred coordinate system from a list of options."""
    if not coordinate_systems:
        return None
    if not isinstance(coordinate_systems, list):
        return coordinate_systems
    for element_type in SpatialDataCONST.ELEMENT_TYPES:
        model_elements = [
            eid for eid in getattr(sdata, element_type) if eid in element_ids
        ]
        for element_id in model_elements:
            for cs in coordinate_systems:
                transform = get_transformation(sdata[element_id], cs)
                if isinstance(transform, Identity):
                    return cs
    return coordinate_systems[0]


class SpatialContext:
    """Final shared/default spatial context after element resolution.

    Element-specific overrides should live on the config. Shared defaults live
    here. Updating :attr:`coordinate_system` invalidates cached ``bbox`` and
    ``bounds`` state because those spatial extents are coordinate-system
    dependent. When ``bbox`` is set, :attr:`bounds` returns ``bbox`` by
    precedence. Table-only or otherwise non-spatial selections do not resolve a
    coordinate system.
    """

    def __init__(
        self,
        bbox: (
            BBox
            | dict[str, float | tuple[float, float]]
            | tuple[float, float, float, float]
            | tuple[float, float, float, float, float, float]
            | None
        ) = None,
        coordinate_system: str | None = None,
        scale: str | int | None = None,
        bounds: (
            BBox
            | dict[str, float | tuple[float, float]]
            | tuple[float, float, float, float]
            | tuple[float, float, float, float, float, float]
            | None
        ) = None,
    ) -> None:
        self.bbox = bbox
        self.scale = scale
        self.bounds = bounds
        self._coordinate_system = coordinate_system

    @classmethod
    def from_resolved_elements(
        cls,
        sdata: SpatialData,
        elements: Sequence[BaseElement],
        context: Self | None = None,
        *,
        coordinate_system: str | bool | None = None,
    ) -> Self:
        """Finalize shared context after elements are resolved.

        Args:
            sdata: The SpatialData instance containing selected elements.
            elements: A sequence of resolved element specifications.
            context: The context request containing resolution parameters.
            coordinate_system: An optional coordinate system to use as a
                preference or override during resolution. If False, coordinate
                system resolution will be skipped and set to None.

        Returns:
            A resolved resolution context.
        """
        element_ids = [
            e.element_id
            for e in elements
            if e.element_type != DataElementType.TABLES
        ]
        #
        context_coordinate_system = (
            context.coordinate_system if context else coordinate_system
        )
        #
        if context_coordinate_system is False or len(element_ids) == 0:
            cs = None
        else:
            coordinate_system = context_coordinate_system
            cs = _validate_coordinate_system_consistency(
                sdata,
                elements=element_ids,
                coordinate_system=context_coordinate_system,
            )
        #
        coordinate_system = _preferred_coordinate_system_from_list(
            sdata, element_ids, coordinate_systems=cs
        )
        #
        return cls(
            bbox=None if context is None else context.bbox,
            coordinate_system=coordinate_system,
        )

    @property
    def coordinate_system(self) -> str | None:
        """Return the resolved coordinate system for this context."""
        return self._coordinate_system

    @coordinate_system.setter
    def coordinate_system(self, value: str | bool | None) -> None:
        """Set the coordinate system for this context."""
        #
        if self._coordinate_system == value:
            return
        #
        if value is False:
            self._coordinate_system = None
        else:
            self._coordinate_system = value
        self.bbox = None
        self.bounds = None

    @property
    def bounds(self) -> BBox | None:
        """Return the bounds for this context."""
        if self.bbox is not None:
            return self.bbox
        return self._bounds

    @bounds.setter
    def bounds(self, value: BBox | dict | tuple | None) -> None:
        """Set the bounds for this context."""
        self._bounds = BBox.from_input(value)

    @property
    def bbox(self) -> BBox | None:
        """Return the bounding box for this context."""
        return self._bbox

    @bbox.setter
    def bbox(self, value: BBox | dict | tuple | None) -> None:
        """Set the bounding box for this context."""
        self._bbox = BBox.from_input(value)


@dataclass(repr=False)
class SpatialElement(BaseElement):
    """Config for spatial elements with shared spatial-context arguments.

    ``bbox`` and ``bounds`` inputs are normalized to :class:`~.BBox` during
    initialization. Element-level values override shared
    :class:`~.SpatialContext` defaults downstream.
    """

    bbox: (
        BBox
        | dict[str, float | tuple[float, float]]
        | tuple[float, float, float, float]
        | tuple[float, float, float, float, float, float]
        | None
    ) = None
    coordinate_system: str | bool | None = None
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


@dataclass(repr=False)
class RasterElement(SpatialElement):
    """Specification for raster elements with optional multiscale selection."""

    scale: int | str | None = None


@dataclass(repr=False)
class ImagesElement(RasterElement):
    """Specification for image elements and optional channel selection."""

    element_type: ClassVar[DataElementType] = DataElementType.IMAGES

    channels: str | int | Sequence[str | int] | None = None
    use_autofluorescence: bool = False


@dataclass(repr=False)
class LabelsElement(RasterElement):
    """Specification for label-image elements."""

    element_type: ClassVar[DataElementType] = DataElementType.LABELS


@dataclass(repr=False)
class ShapesElement(SpatialElement):
    """Specification for shapes elements and table-derived filters."""

    element_type: ClassVar[DataElementType] = DataElementType.SHAPES

    column: QueryConfigSet | Mapping[str, QueryConfig] = field(
        default_factory=QueryConfigSet
    )
    groups: QueryConfigSet | Mapping[str, QueryConfig] = field(
        default_factory=QueryConfigSet
    )
    table_name: str | None = None
    instance_key: str | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        self.column = QueryConfigSet.parse(self.column, "column")
        self.groups = QueryConfigSet.parse(self.groups, "groups")


@dataclass(repr=False)
class PointsElement(SpatialElement):
    """Specification for points elements and table-derived filters."""

    element_type: ClassVar[DataElementType] = DataElementType.POINTS

    column: QueryConfigSet | Mapping[str, QueryConfig] = field(
        default_factory=QueryConfigSet
    )
    groups: QueryConfigSet | Mapping[str, QueryConfig] = field(
        default_factory=QueryConfigSet
    )
    table_name: str | None = None
    instance_key: str | tuple[str, str] | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        self.column = QueryConfigSet.parse(self.column, "column")
        self.groups = QueryConfigSet.parse(self.groups, "groups")


@dataclass(repr=False)
class TablesElement(BaseElement):
    """Specification for table elements and query targets."""

    element_type: ClassVar[DataElementType] = DataElementType.TABLES

    column: QueryConfigSet | Mapping[str, QueryConfig] = field(
        default_factory=QueryConfigSet
    )
    groups: QueryConfigSet | Mapping[str, QueryConfig] = field(
        default_factory=QueryConfigSet
    )
    layer_name: str | None = None
    dtype: str | None = None

    def __post_init__(self) -> None:
        self.column = QueryConfigSet.parse(self.column, "column")
        self.groups = QueryConfigSet.parse(self.groups, "groups")

    def validate_dtype(self, table: AnnData) -> bool:
        """Return whether ``table`` matches this element's datatype filter."""
        if self.dtype is None:
            return True
        keys = get_sidus_keys(table)
        return self.dtype == keys[0]


ELEMENT_CONFIG_CLASSES: dict[DataElementType, type[BaseElement]] = {
    DataElementType.IMAGES: ImagesElement,
    DataElementType.LABELS: LabelsElement,
    DataElementType.SHAPES: ShapesElement,
    DataElementType.POINTS: PointsElement,
    DataElementType.TABLES: TablesElement,
}

ELEMENT_CONFIG_FIELDS: dict[DataElementType, list[str]] = {
    DataElementType.IMAGES: ["channels", "scale", "use_autofluorescence"],
    DataElementType.LABELS: ["scale"],
    DataElementType.SHAPES: ["instance_key"],
    DataElementType.POINTS: ["instance_key"],
    DataElementType.TABLES: ["dtype", "layer_name"],
}
