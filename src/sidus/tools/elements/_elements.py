"""Element query and resolved element configuration classes."""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, fields
from types import MappingProxyType
from typing import Any, ClassVar, Self, TypeAlias

from IPython.lib.pretty import pretty
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)
from spatialdata import SpatialData
from spatialdata.transformations import Identity, get_transformation

from sidus.logging.exceptions import DirectElementAssignmentError, ElementInputTypeError
from sidus.shared._types import BBoxInputType, ElementType
from sidus.tools.elements._types import ELEMENT_PROPERTY_REGISTRY, DataElementType
from sidus.tools.query._query import Query, QueryNormalizer
from sidus.utils._spatial import (
    BBox,
    _validate_coordinate_system_consistency,
    _validate_transform_attrs,
)
from sidus.utils._utils import _parse_dataclass_fields


class ElementRequest(BaseModel):
    """Type-agnostic request created from user input before sdata lookup.

    See the public wrapper :func:`~.element_request` for details on usage.
    """

    element_type: DataElementType | None = None
    element_id: str | None = None
    sampleid: str | None = None
    name: str | None = None
    direct: bool = False
    kwargs: QueryNormalizer = Field(default_factory=QueryNormalizer)
    model_config = ConfigDict(
        extra="allow", revalidate_instances="always", coerce_numbers_to_str=True
    )

    @property
    def resolution_key(
        self,
    ) -> tuple[DataElementType | None, str | None, str | None, str | None]:
        """Return a hashable key for the element request."""
        return (self.element_type, self.element_id, self.sampleid, self.name)

    @field_validator("element_type", mode="before")
    @classmethod
    def _validate_element_type(cls, value: Any) -> Any:
        """Validate the element type."""
        return DataElementType.parse(value, as_list=False)

    @staticmethod
    def _to_return_dict(
        element_type: DataElementType | str | None,
        element_id: Mapping[str, Any],
        sampleid: str | int | None,
        name: str | int | None,
        *,
        direct: bool = False,
        kwargs: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return a dictionary representation of the element request."""
        kwargs = dict(kwargs or {})
        old_keys = kwargs.pop("kwargs", {})
        #
        if isinstance(old_keys, QueryNormalizer):
            old_keys = {"query": old_keys.query, **old_keys.base_config}
        #
        return _parse_dataclass_fields(
            ElementRequest,
            {
                "element_type": element_type,
                "element_id": element_id,
                "sampleid": sampleid,
                "name": name,
                "direct": direct,
                **old_keys,
                **kwargs,
            },
        )

    @staticmethod
    def _parse(
        element_type: DataElementType | str | None = None,
        element_id: Self | ElementType | int | str | Mapping[str | int, Any] | None = None,
        sampleid: str | int | None = None,
        name: str | int | None = None,
        *,
        use_keys: bool = True,
        **kwargs: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        """Parse one non-direct named config into an element request.

        See :func:`~.element_request` for a details on usage.
        """
        if isinstance(element_id, ElementRequest):
            element = element_id.model_dump(exclude_none=True)
            element["kwargs"] = {**element.pop("kwargs", {}), **kwargs}
            return {"sampleid": sampleid, "element_type": element_type, **element}
        if element_id is None:
            element_id = name if sampleid is None else None
        elif isinstance(element_id, Mapping):
            kwargs = element_id
            element_id = name
        elif isinstance(element_id, str | int):
            name = name if use_keys else element_id
        else:
            raise ElementInputTypeError(element_type, element_id, sampleid, name)
        #
        return ElementRequest._to_return_dict(
            element_type, element_id, sampleid, name, kwargs=kwargs
        )

    @model_validator(mode="before")
    @classmethod
    def validate_data(cls, data: Any) -> Self:
        """Normalize one element request and register direct data after validation."""
        if isinstance(data, dict):
            return ElementRequest._parse(**data)
        if isinstance(data, ElementRequest):
            return ElementRequest._parse(element_id=data)
        return data

    @model_validator(mode="after")
    def validate_kwargs_as_element_properties(self) -> Self:
        """Validate that the kwargs are valid element properties."""
        invalid = sorted(
            {key for key in self.kwargs.base_config if key not in ELEMENT_PROPERTY_REGISTRY}
        )
        if invalid:
            msg = (
                f"Invalid element properties: {', '.join(invalid)} "
                f"for element type '{self.element_type}'."
            )
            raise ValueError(msg)
        return self


class DirectElementRequest:
    """Context manager to register a direct element in a SpatialData instance."""

    def __init__(
        self,
        element_type: DataElementType | str | None = None,
        element: ElementType | Mapping[str | int, ElementType] | None = None,
        sampleid: str | int | None = None,
        name: str | int | None = None,
        *,
        coordinate_system: str | bool | None = None,
        kwargs: Mapping[str, Any] = MappingProxyType({}),
    ) -> None:
        # Parse the element and its associated metadata if its a mapping.
        # Keys in the mapping override the input metadata. Similar to
        # the behavior of the :class:`~.ElementRequest` constructor.
        element_kwargs = dict(kwargs)
        #
        if isinstance(element, Mapping) and not isinstance(element, ElementType):
            if element_kwargs:
                msg = (
                    "Direct element input pass as a mapping and have additional kwargs. "
                    f"Got {element} and {element_kwargs}."
                )
                raise ValueError(msg)
            element_kwargs = dict(element)
            name = element_kwargs.pop("name", name)
            sampleid = element_kwargs.pop("sampleid", sampleid)
            element = element_kwargs.pop("element", None)
        #
        self.element = element
        self._sampleid = sampleid
        self._name = name
        self.element_type = DataElementType.from_data(element, element_type, validate=True)
        _validate_transform_attrs(self.element, coordinate_system=coordinate_system)
        self.kwargs = element_kwargs

    @property
    def name(self) -> str | None:
        """Return the name for this direct element.

        If the name is a string, it is used as the suffix for the element ID. Otherwise,
        the element type is appended for whatever is provided (replacing ``None``
        with '0'), with the assumption that an integer is an index for the element.

        Raises:
            TypeError: If the name is not a ``None``, a string or an integer.
        """
        if self._name is not None and not isinstance(self._name, str | int):
            msg = f"Direct element name must be a string or integer. Got {self._name}."
            raise TypeError(msg)
        if self._name is not None and isinstance(self._name, str):
            return self._name
        etypeid = (
            f"0_{self.element_type}"
            if self._name is None
            else f"{self._name}_{self.element_type}"
        )
        return etypeid if self.element_type != "tables" else etypeid.replace("s", "")

    @property
    def sampleid(self) -> str | None:
        """Return the sample ID for this direct element."""
        return "input" if self._sampleid is None else str(self._sampleid)

    @property
    def element_id(self) -> str:
        """Generate a stable element key for direct element registration."""
        return f"{self.sampleid}_{self.name}"

    @property
    def resolution_key(
        self,
    ) -> tuple[DataElementType | None, str | None, str | None, str | None]:
        """Return a hashable key for the element request."""
        return (self.element_type, self.element_id, self.sampleid, self.name)

    @property
    def request(self) -> ElementRequest:
        """Return an ElementRequest for this direct element."""
        return ElementRequest(
            element_type=self.element_type,
            element_id=self.element_id,
            sampleid=self.sampleid,
            name=self.name,
            direct=True,
            kwargs=self.kwargs,
        )

    def register(self, sdata: SpatialData) -> None:
        """Register the direct element in the SpatialData instance.

        Args:
            sdata: The SpatialData instance to register the element in.
        """
        if self.element_id in sdata and sdata[self.element_id] is not self.element:
            raise DirectElementAssignmentError(self.element_type, self.element_id)
        sdata[self.element_id] = self.element

    def with_context(
        self, sampleid: str | None = None, name: str | None = None, **kwargs: Mapping[str, Any]
    ) -> Self:
        """Return a new DirectElementRequest with updated kwargs."""
        element_kwargs = dict(kwargs)
        return DirectElementRequest(
            element_type=self.element_type,
            element=self.element,
            sampleid=sampleid or self._sampleid,
            name=name or self._name,
            kwargs={**self.kwargs, **element_kwargs},
        )


def is_direct_element_input(
    element_id: ElementType | int | str | Mapping[str | int, Any] | None,
) -> bool:
    """Check if the request is a direct element request."""
    return isinstance(element_id, ElementType) or (
        isinstance(element_id, Mapping) and isinstance(element_id.get("element"), ElementType)
    )


def element_request(
    element_type: DataElementType | str,
    element_id: (
        ElementRequest | ElementType | int | str | Mapping[str | int, Any] | None
    ) = None,
    sampleid: str | int | None = None,
    name: str | int | None = None,
    **kwargs,
) -> ElementRequest | DirectElementRequest:
    """Create an :class:`~.ElementRequest` for a SpatialData element.

    Requests carry unresolved user selectors before they are matched against a
    :class:`~spatialdata.SpatialData` container. ``element_type`` inputs are
    normalized to :class:`~.DataElementType` during initialization, and extra
    keyword arguments are normalized into a :class:`~.QueryNormalizer`.

    This convenience helper creates the requests for spatial elements and tables.

    Args:
        element_type: Element type, which may be used for disambiguation during resolution.
            Multi-typed requests are forced to ``None`` because element ids are unique in
            :class:`~spatialdata.SpatialData` and cannot resolve to multiple element types.
        element_id: key, suffix, identifier, direct element object, or mapping of
            element-specific configuration.
        sampleid: Sampleid for the request, used as an optional prefix for element lookup in
            the SpatialData instance. Requests without a sample ID apply to all samples.
        name: Alias used for downstream processing and labeling. In processing the mapping
            key or sequence index associated with the ``element`` is used.
        direct: Whether this request came from a direct element object rather than an element
            key lookup in an existing container.
        sdata: SpatialData instance used to register direct element objects. If provided,
            direct elements are added to ``sdata`` and ``element`` is set to a generated key
            using the detected element type.
        coordinate_system: Coordinate system used to validate direct element objects. If
            provided, direct elements are validated to ensure they are in the queried
            coordinate system, if they do have the queried coordinate system an ``Identity``
            transformation is set. If no coordinate system was provided and the element does
            not have a transformation, a 'global' transformation is set.
        use_keys: Whether scalar ``element`` input should use ``name`` in their ``name``
            field. Sequence-style parsing sets this to ``False`` so the ``element`` is also
            the ``name``. Used during configuration.
        **kwargs: Additional keyword arguments to include in the request. These are skipped for
            configuration. Additional kwargs include ``column``, ``where``, ``bbox``.

    Returns:
        A normalized :class:`~.ElementRequest` to be resolved against a
        :class:`~spatialdata.SpatialData` instance by the :class:`~.ElementResolver`.
    """
    if is_direct_element_input(element_id):
        request = DirectElementRequest(
            element_type=element_type,
            element=element_id,
            sampleid=sampleid,
            name=name,
            **kwargs,
        )
    else:
        request = ElementRequest(
            element_type=element_type,
            element_id=element_id,
            sampleid=sampleid,
            name=name,
            **kwargs,
        )
    if request.element_type is None:
        msg = (
            "'element_type' must be provided to create an element request."
            f"Got {element_type} with type {type(element_type).__name__}."
        )
        raise ValueError(msg)
    return request


def image(
    element_id: (
        ElementRequest | ElementType | int | str | Mapping[str | int, Any] | None
    ) = None,
    sampleid: str | int | None = None,
    name: str | int | None = None,
    **kwargs,
) -> ElementRequest:
    """Create an :class:`~.ElementRequest` for image elements."""
    return element_request(DataElementType.IMAGES, element_id, sampleid, name, **kwargs)


def shape(
    element_id: (
        ElementRequest | ElementType | int | str | Mapping[str | int, Any] | None
    ) = None,
    sampleid: str | int | None = None,
    name: str | int | None = None,
    **kwargs,
) -> ElementRequest:
    """Create an :class:`~.ElementRequest` for shape elements."""
    return element_request(DataElementType.SHAPES, element_id, sampleid, name, **kwargs)


def point(
    element_id: (
        ElementRequest | ElementType | int | str | Mapping[str | int, Any] | None
    ) = None,
    sampleid: str | int | None = None,
    name: str | int | None = None,
    **kwargs,
) -> ElementRequest:
    """Create an :class:`~.ElementRequest` for points elements."""
    return element_request(DataElementType.POINTS, element_id, sampleid, name, **kwargs)


def label(
    element_id: (
        ElementRequest | ElementType | int | str | Mapping[str | int, Any] | None
    ) = None,
    sampleid: str | int | None = None,
    name: str | int | None = None,
    **kwargs,
) -> ElementRequest:
    """Create an :class:`~.ElementRequest` for label elements."""
    return element_request(DataElementType.LABELS, element_id, sampleid, name, **kwargs)


def table(
    element_id: (
        ElementRequest | ElementType | int | str | Mapping[str | int, Any] | None
    ) = None,
    sampleid: str | int | None = None,
    name: str | int | None = None,
    **kwargs,
) -> ElementRequest:
    """Create an :class:`~.ElementRequest` for table elements."""
    return element_request(DataElementType.TABLES, element_id, sampleid, name, **kwargs)


@dataclass(repr=False)
class BaseElement:
    """Resolved typed element config.

    A base class the configuration of an element in a :class:`~spatialdata.SpatialData`
    instance that downstream handlers use for selection, filtering, plotting, or table
    annotation. Subclasses register themselves by :class:`~.DataElementType`. Typically
    created by :class:`~.ElementResolver` after resolving a user request against a
    :class:`~spatialdata.SpatialData` instance.

    Args:
        name: Optional user-facing alias or logical name.
        element_id: The key for the element in the :class:`~spatialdata.SpatialData` instance.
        sampleid: Optional sample ID associated with the element.
        kwargs: Additional element-specific configuration not represented by
            typed dataclass fields.
    """

    element_type: ClassVar[DataElementType]
    registry: ClassVar[dict[DataElementType, type[Self]]] = {}
    #
    _identity: ClassVar[list[str]] = ["element_id", "sampleid", "name"]
    _context: ClassVar[list[str]] = ["coordinate_system", "bbox", "bounds"]
    _query: ClassVar[list[str]] = ["query"]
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
            msg = f"Duplicate class registered for kind {kind!r}"
            raise ValueError(msg)

        BaseElement.registry[kind] = cls

    def __post_init__(self) -> None:
        """Post-initialization to ensure kwargs is a dictionary."""
        self._show = [
            f.name
            for f in fields(self)
            if f.name not in ["kwargs", *self._identity, *self._context, *self._query]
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
        """Return a stable logical identifier for this element."""
        return self.name or self.element_id

    def _repr_section(self, p: Any, title: str, items: Mapping[str, Any]) -> None:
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

    def _repr_pretty_(self, p: Any, cycle: bool) -> None:  # noqa: FBT001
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
        self._repr_section(p, "Spatial Context", dict(self._iter_fields(self._context)))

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

    bbox: BBoxInputType | BBox | None = None
    coordinate_system: str | bool | None = None
    bounds: BBoxInputType | BBox | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        self.bbox = BBox.from_input(self.bbox)
        self.bounds = BBox.from_input(self.bounds)
        if isinstance(self.coordinate_system, bool):
            self.coordinate_system = None


@dataclass(repr=False)
class RasterElement(SpatialElement):
    """Specification for raster elements with optional multiscale selection."""

    scale: int | str | None = None


@dataclass(repr=False)
class AnnotatedElement(BaseElement):
    """Specification for elements with optional annotation filters."""

    query: Query = field(default_factory=Query)

    def __post_init__(self) -> None:
        super().__post_init__()
        self.query = Query(self.query)

    def _repr_pretty_(self, p: Any, cycle: bool) -> None:  # noqa: FBT001
        """Subclass using super() to inherit formatting."""
        if cycle:
            p.text(f"{self.__class__.__name__}(...)")
            return
        #
        super()._repr_pretty_(p, cycle)
        #
        if hasattr(self, "query") and self.query is not None and isinstance(self.query, Query):
            self._repr_section(p, "Query", self.query.model_dump(exclude_none=True))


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


ElementObjectType: TypeAlias = (
    ImagesElement | LabelsElement | ShapesElement | PointsElement | TablesElement
)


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
        bbox: BBoxInputType | BBox | None = None,
        *,
        coordinate_system: str | bool | None = None,
        scale: str | int | None = None,
        bounds: BBoxInputType | BBox | None = None,
    ) -> None:
        self.bbox = bbox
        self.scale = scale
        self.bounds = bounds
        self._coordinate_system = coordinate_system

    @classmethod
    def from_resolved_elements(
        cls,
        sdata: SpatialData,
        elements: list[ElementObjectType],
        context: Self | None = None,
        *,
        coordinate_system: str | bool | None = None,
    ) -> Self:
        """Finalize shared context after elements are resolved.

        Args:
            sdata: The SpatialData instance containing selected elements.
            elements: A sequence of resolved element specifications.
            context: The context query containing resolution parameters.
            coordinate_system: An optional coordinate system to use as a
                preference or override during resolution. If False, coordinate
                system resolution will be skipped and set to None.

        Returns:
            A resolved resolution context.
        """
        element_ids = [
            e.element_id for e in elements if e.element_type != DataElementType.TABLES
        ]
        # pylint: disable=protected-access
        context_coordinate_system = (
            context._coordinate_system if context else coordinate_system  # noqa: SLF001
        )
        #
        if context_coordinate_system is False or len(element_ids) == 0:
            cs = None
        else:
            cs = _validate_coordinate_system_consistency(
                sdata, elements=element_ids, coordinate_system=context_coordinate_system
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
        for element_type in DataElementType.spatial():
            model_elements = [
                eid for eid in getattr(sdata, element_type) if eid in element_ids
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
        if isinstance(self._coordinate_system, bool):
            return None
        return self._coordinate_system

    @coordinate_system.setter
    def coordinate_system(self, value: str | bool | None) -> None:
        """Set the coordinate system for this context."""
        #
        if self._coordinate_system == value:
            return
        #
        self._coordinate_system = None if value is False else value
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
