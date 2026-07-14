"""Element request and resolved element configuration classes."""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, fields
from typing import Any, ClassVar, Self

from IPython.lib.pretty import pretty
from spatialdata import SpatialData
from spatialdata.models import get_model
from spatialdata.transformations import Identity, get_transformation

from sidus.shared._constants import SpatialDataCONST
from sidus.shared._types import ElementType
from sidus.shared.utils._spatial import (
    BBox,
    _validate_coordinate_system_consistency,
    _validate_transform_attrs,
)
from sidus.shared.utils._utils import BaseStrEnum, _parse_dataclass_fields
from sidus.tools.elements._query_config import (
    QueryConfigNormalizer,
    QueryConfigSet,
)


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
        raise TypeError(
            f"Invalid element_type {element_type!r}. Must be a string, "
            "DataElementType, or list of DataElementTypes."
            f"Got type {type(element_type)!r}."
        )

    @classmethod
    def from_data(
        cls, data: Any, coordinate_system: str | None = None
    ) -> Self | None:
        """Return the element type for a direct spatial element object."""
        if isinstance(data, ElementType):
            _validate_transform_attrs(data, coordinate_system)
            return cls(SpatialDataCONST.MODEL_TO_ELEMENT_TYPE[get_model(data)])
        return None

    @classmethod
    def is_type(
        cls,
        value: str | Self | None,
        element_type: str | Self | list[str | Self] | None = None,
        *,
        none_as_all: bool = True,
    ) -> bool:
        """Check if this element type matches a given string or enum value."""
        element_type = cls.parse(element_type, none_as_all=True)
        if none_as_all:
            return value is None or value in element_type
        return value is not None and value in element_type

    @classmethod
    def is_data_element_type(
        cls,
        data: Any,
        element_type: str | Self | list[str | Self] | None = None,
        coordinate_system: str | None = None,
    ) -> bool:
        """Check if this direct data object matches a given element type."""
        _type = cls.from_data(data, coordinate_system)
        return _type is not None and cls.is_type(_type, element_type)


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

    element_type: DataElementType | str | None = None
    element_id: str | None = None
    sampleid: str | None = None
    name: str | None = None
    direct: bool = False
    kwargs: dict[str, Any] | QueryConfigNormalizer = field(
        default_factory=QueryConfigNormalizer
    )

    def __post_init__(self) -> None:
        self.kwargs = QueryConfigNormalizer.normalize(self.kwargs)
        self.element_type = DataElementType.parse(
            self.element_type, as_list=False
        )
        self.element_id = (
            self.element_id if self.element_id is None else str(self.element_id)
        )
        self.sampleid = (
            self.sampleid if self.sampleid is None else str(self.sampleid)
        )
        self.name = self.name if self.name is None else str(self.name)

    @property
    def resolution_key(
        self,
    ) -> tuple[DataElementType | None, str | None, str | None, str | None]:
        """Return a hashable key for the request."""
        return (self.element_type, self.element_id, self.sampleid, self.name)

    @classmethod
    def _from_element_type(
        cls,
        value: ElementType,
        sampleid: str | int | None = None,
        key: str | int | None = None,
        sdata: SpatialData | None = None,
        coordinate_system: str | None = None,
        kwargs: Mapping[str, Any] | None = None,
    ) -> Self:
        """Register a direct element in ``sdata`` and return its request.

        The generated element key has the form
        ``<sampleid>_<key>_<detected_element_type>``. Missing sample IDs use
        ``"input"`` and missing mapping keys use ``"0"``.
        """
        element_type = DataElementType.from_data(
            value, coordinate_system=coordinate_system
        )
        #
        if sdata is None:
            msg = (
                f"Cannot assign direct {element_type!r} element to generated "
                f"key {key!r} because no SpatialData container was provided. "
            )
            raise ValueError(msg)
        #
        key = key or "0"
        sampleid = sampleid or "input"
        #
        if not key.endswith(f"_{element_type}"):
            key = f"{key}_{element_type}"
        element_key = f"{sampleid}_{key}"
        #
        if element_key in sdata:
            msg = (
                f"Cannot assign direct {element_type!r} element to generated "
                f"key {element_key!r} because that key already exists in the "
                "SpatialData container. Provide a unique mapping key/name or "
                "sampleid for the direct element."
            )
            raise ValueError(msg)
        #
        sdata[element_key] = value
        #
        return cls(
            element_type, element_key, sampleid, key, direct=True, kwargs=kwargs
        )

    @classmethod
    def _from_mapping(
        cls,
        element_id: Mapping[str, Any],
        element_type: DataElementType | str | None,
        sampleid: str | int | None,
        name: str | int | None,
    ) -> Self:
        """Parse mapping-style element request input."""
        input_args = {
            "element_type": element_type,
            "element_id": name,
            "sampleid": sampleid,
            "name": name,
            **element_id,
        }
        fld_kwargs = _parse_dataclass_fields(cls, input_args)
        return cls(**fld_kwargs)

    @classmethod
    def _from_request(
        cls,
        value: Self,
        element_type: DataElementType | str | None,
        sampleid: str | int | None,
    ) -> Self:
        """Parse an existing request with provided fallback context."""
        e = element_type if value.element_type is None else value.element_type
        sample = sampleid if value.sampleid is None else value.sampleid
        #
        return cls(
            e, value.element_id, sample, value.name, value.direct, value.kwargs
        )

    @classmethod
    def parse(
        cls,
        element_type: DataElementType | str | None = None,
        element: Any | None = None,
        sampleid: str | int | None = None,
        name: str | int | None = None,
        sdata: SpatialData | None = None,
        coordinate_system: str | None = None,
        *,
        use_keys: bool = True,
        **kwargs,
    ) -> Self:
        """Parse one non-direct named config into a request.

        Args:
            element_type: Element in a SpatialData instance to select from,
                such as ``"images"`` or ``"tables"``.
            element: Optional concrete key, suffix, or identifier to resolve.
                Allows input to be parsed from a mapping, an existing request,
                or a direct element object.
            sampleid: Optional sampleid for the request, used as an optional
                prefix for element lookup in the SpatialData instance.
            name: Optional alias used for downstream processing and labeling.
                In processing the mapping key or sequencevindex associated with
                the ``element`` is used.
            sdata: An optional SpatialData instance used to register direct
                element objects. If provided, direct elements are added to
                ``sdata`` and ``element`` is set to a generated key using
                the detected element type.
            coordinate_system: An optional coordinate system used to validate
                direct element objects. If provided, direct elements are
                validated to ensure they are in the requested coordinate
                system, if they do have the requested coordinate system
                an ``Identity`` transformation is set. If no coordinate
                system was provided and the element does not have a
                transformation, a 'global' transformation is set.
            use_keys: Whether scalar ``element`` input should use ``name``
                in their ``name`` field. Sequence-style parsing sets this to
                ``False`` so the ``element`` is also the ``name``.
            **kwargs: Additional keyword arguments to include in the request.
                These are skipped for mappings and existing requests, which
                are assumed to already contain the relevant configuration.
        """
        if DataElementType.is_data_element_type(
            element, element_type, coordinate_system
        ):
            return cls._from_element_type(
                element, sampleid, name, sdata, coordinate_system, kwargs
            )
        #
        if isinstance(element, Mapping):
            return cls._from_mapping(element, element_type, sampleid, name)
        #
        if isinstance(element, cls):
            return cls._from_request(element, element_type, sampleid)
        #
        if element is None:
            element = name if sampleid is None else None
            return cls(element_type, element, sampleid, name, kwargs=kwargs)
        #
        if isinstance(element, str | int):
            name = name if use_keys else element
            return cls(element_type, element, sampleid, name, kwargs=kwargs)
        #
        raise TypeError(
            f"{element_type!r} values must be mappings, str, int, "
            f"direct elements, or None; got type {type(element).__name__} "
            f"for key {name!r}."
        )


def element_request(
    element_type: DataElementType | str,
    element: Any = None,
    sampleid: str | None = None,
    name: str | None = None,
    **kwargs,
) -> ElementRequest:
    """Create an :class:`~.ElementRequest` for a SpatialData element.

    This convenience helper supports spatial elements and tables. Additional
    keyword arguments are stored on the request and normalized by
    :class:`~.QueryConfigNormalizer` for downstream resolution.

    Args:
        element_type: Element in a SpatialData instance to select from,
            such as ``"images"`` or ``"tables"``.
        element: Optional key, suffix, or identifier to resolve.
            Allows input to be parsed from a mapping, an existing request,
            or a direct element object.
        sampleid: Optional sampleid for the request, used as an optional
            prefix for element lookup in the SpatialData instance.
        name: Optional alias used for downstream processing and labeling.
            In processing the mapping key or sequencevindex associated with
            the ``element`` is used.
        sdata: An optional SpatialData instance used to register direct
            element objects. If provided, direct elements are added to
            ``sdata`` and ``element`` is set to a generated key using
            the detected element type.
        coordinate_system: An optional coordinate system used to validate
            direct element objects. If provided, direct elements are
            validated to ensure they are in the requested coordinate
            system, if they do have the requested coordinate system
            an ``Identity`` transformation is set. If no coordinate
            system was provided and the element does not have a
            transformation, a 'global' transformation is set.
        use_keys: Whether scalar ``element`` input should use ``name``
            in their ``name`` field. Sequence-style parsing sets this to
            ``False`` so the ``element`` is also the ``name``.
        **kwargs: Additional keyword arguments to include in the request.
            These are skipped for mappings and existing requests, which
            are assumed to already contain the relevant configuration.
            Additional kwargs include ``column``, ``groups``, ``bbox``.

    Returns:
        A normalized element request, which can be used by the
        :class:`~.ElementResolver` to resolve an element against a
        :class:`~spatialdata.SpatialData` instance.
    """
    request = ElementRequest.parse(
        element_type, element, sampleid, name, **kwargs
    )
    if request.element_type is None:
        msg = (
            "``element_type`` must be provided to create an element request."
            f"Got {element_type} with type {type(element_type).__name__}."
        )
        raise ValueError(msg)
    return request


def images(*args, **kwargs) -> ElementRequest:
    """Create an :class:`~.ElementRequest` for image elements."""
    return element_request(DataElementType.IMAGES, *args, **kwargs)


def shapes(*args, **kwargs) -> ElementRequest:
    """Create an :class:`~.ElementRequest` for shape elements."""
    return element_request(DataElementType.SHAPES, *args, **kwargs)


def points(*args, **kwargs) -> ElementRequest:
    """Create an :class:`~.ElementRequest` for points elements."""
    return element_request(DataElementType.POINTS, *args, **kwargs)


def labels(*args, **kwargs) -> ElementRequest:
    """Create an :class:`~.ElementRequest` for label elements."""
    return element_request(DataElementType.LABELS, *args, **kwargs)


def tables(*args, **kwargs) -> ElementRequest:
    """Create an :class:`~.ElementRequest` for table elements."""
    return element_request(DataElementType.TABLES, *args, **kwargs)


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
    registry: ClassVar[dict[DataElementType, type[Self]]] = {}
    #
    _identity: ClassVar[list[str]] = ["element_id", "sampleid", "name"]
    _context: ClassVar[list[str]] = ["coordinate_system", "bbox", "bounds"]
    _query: ClassVar[list[str]] = ["column", "groups"]
    #
    element_id: str
    sampleid: str | None = None
    name: str | None = None
    kwargs: dict[str, Any] = field(default_factory=dict)

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)

        kind = getattr(cls, "element_type", None)
        if kind is None:
            return

        if kind in BaseElement.registry:
            raise ValueError(f"Duplicate class registered for kind {kind!r}")

        BaseElement.registry[kind] = cls

    def __post_init__(self) -> None:
        """Post-initialization to ensure kwargs is a dictionary."""
        self._show = [
            f.name
            for f in fields(self)
            if f.name
            not in ["kwargs", *self._identity, *self._context, *self._query]
        ]

    def __str__(self) -> str:
        """Return a concise string representation of this element."""
        return pretty(self)

    @classmethod
    def from_inputs(
        cls,
        element_type: DataElementType | str | None = None,
        request: ElementRequest | None = None,
        **kwargs,
    ) -> Self:
        """Create an element config from user-style keyword inputs."""
        if request is not None:
            kwargs.setdefault("sampleid", request.sampleid)
            kwargs.setdefault("name", request.name)
        #
        if element_type is not None:
            fld_kwargs = _parse_dataclass_fields(
                cls.registry[DataElementType(element_type)], kwargs
            )
            return cls.registry[DataElementType(element_type)](**fld_kwargs)
        #
        fld_kwargs = _parse_dataclass_fields(cls, kwargs)
        return cls(**fld_kwargs)

    @property
    def alias(self) -> str:
        """Return a stable logical layer identifier for this element."""
        return self.name or self.element_id

    def _repr_section(self, p, title: str, items: Mapping[str, Any]) -> None:
        """Return a formatted section of the representation."""
        if not items:
            return
        with p.indent(4):
            p.breakable()
            p.text(f"|- {title}: [")
            for i, (key, value) in enumerate(items.items()):
                if i:
                    p.text(", ")
                p.text(f"{key}: {value!r}")
            p.text("]")

    def _repr_pretty_(self, p, cycle) -> None:
        """Return a detailed string representation of this element."""
        #
        if cycle:
            p.text(f"{self.__class__.__name__}(...)")
            return
        #
        p.text(f"{self.__class__.__name__}:")
        #
        self._repr_section(p, "Keys", dict(self._iter_fields(self._identity)))
        self._repr_section(p, "Properties", dict(self._iter_fields()))
        self._repr_section(p, "Keyword Arguments", self.kwargs)
        self._repr_section(
            p, "Spatial Context", dict(self._iter_fields(self._context))
        )
        for field_name, query_field in self._iter_fields(self._query):
            if query_field is None:
                continue
            if not isinstance(query_field, QueryConfigSet):
                raise TypeError(
                    f"Expected QueryConfigSet for field {field_name!r}, "
                    f"got {type(query_field).__name__}."
                )
            query_dict = {
                q.field: q.to_dict("field", operators_as_strings=True)
                for q in query_field.queries
            }
            self._repr_section(p, f"{field_name.title()}", query_dict)

    def _iter_fields(
        self, field_names: Sequence[str] | None = None
    ) -> Iterator[tuple[str, Any]]:
        """Iterate over configured fields on this element.

        Args:
            field_names: Optional field names to inspect. If omitted, all
                config fields for this element type are considered.
        """
        for name in self._show if field_names is None else field_names:
            yield name, getattr(self, name, None)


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
        super().__post_init__()
        self.bbox = BBox.from_input(self.bbox)
        self.bounds = BBox.from_input(self.bounds)


@dataclass(repr=False)
class RasterElement(SpatialElement):
    """Specification for raster elements with optional multiscale selection."""

    scale: int | str | None = None


@dataclass(repr=False)
class AnnotatedElement(BaseElement):
    """Specification for elements with optional annotation filters."""

    column: QueryConfigSet = field(default_factory=QueryConfigSet)
    groups: QueryConfigSet = field(default_factory=QueryConfigSet)

    def __post_init__(self) -> None:
        super().__post_init__()
        self.column = QueryConfigSet.parse(self.column)
        self.groups = QueryConfigSet.parse(self.groups)


@dataclass(repr=False)
class AnnotatedSpatialElement(SpatialElement, AnnotatedElement):
    """Specification for spatial elements with optional annotation filters."""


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
class ShapesElement(AnnotatedSpatialElement):
    """Specification for shapes elements and table-derived filters."""

    element_type: ClassVar[DataElementType] = DataElementType.SHAPES


@dataclass(repr=False)
class PointsElement(AnnotatedSpatialElement):
    """Specification for points elements and table-derived filters."""

    element_type: ClassVar[DataElementType] = DataElementType.POINTS


@dataclass(repr=False)
class TablesElement(AnnotatedElement):
    """Specification for table elements and query targets."""

    element_type: ClassVar[DataElementType] = DataElementType.TABLES

    layer_name: str | None = None
    dtype: str | None = None


class SpatialContext:
    """Final shared/default spatial context after element resolution.

    Element-specific overrides should live on the config. Shared defaults live
    here. Updating :attr:`coordinate_system` invalidates cached ``bbox`` and
    ``bounds`` state because those spatial extents are coordinate-system
    dependent. When ``bbox`` is set, :attr:`bounds` returns ``bbox`` by
    precedence. Table-only selections do not resolve a coordinate system.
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
        *,
        coordinate_system: str | bool | None = None,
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
        elements: list[
            ImagesElement
            | LabelsElement
            | ShapesElement
            | PointsElement
            | TablesElement
        ],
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
        coordinate_system = cls._preferred_coordinate_system_from_list(
            sdata, element_ids, coordinate_systems=cs
        )
        # pylint: disable=protected-access
        return cls(
            bbox=None if context is None else context.bbox,
            bounds=None if context is None else context._bounds,  # noqa: SLF001
            coordinate_system=coordinate_system,
        )

    @staticmethod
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
                eid
                for eid in getattr(sdata, element_type)
                if eid in element_ids
            ]
            for element_id in model_elements:
                for cs in coordinate_systems:
                    transform = get_transformation(sdata[element_id], cs)
                    if isinstance(transform, Identity):
                        return cs
        return coordinate_systems[0]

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
