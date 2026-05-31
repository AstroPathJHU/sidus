"""Defines Element Specification classes and related utilities for parsing."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from enum import StrEnum
from typing import Any, Self

from anndata import AnnData

from sidus.shared._constants import SpatialDataCONST
from sidus.shared.utils._spatial import (
    BBox,
    _validate_coordinate_system_consistency,
)
from sidus.shared.utils._tables import get_sidus_keys
from sidus.shared.utils._utils import _parse_dataclass_fields
from sidus.tools.elements._targetconfig import (
    TargetConfig,
    TargetConfigNormalizer,
)


class DataElementType(StrEnum):
    """Types of spatialdata elements."""

    IMAGES = "images"
    LABELS = "labels"
    SHAPES = "shapes"
    POINTS = "points"
    TABLES = "tables"


ALL_ELEMENT_TYPES = [DataElementType(e) for e in SpatialDataCONST.ELEMENT_TYPES]
SPATIAL_ELEMENT_TYPES = [
    DataElementType.IMAGES,
    DataElementType.LABELS,
    DataElementType.SHAPES,
    DataElementType.POINTS,
]


@dataclass
class ElementRequest:
    """Type-agnostic request created from user input before sdata lookup.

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
    direct: bool = False
    kwargs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.kwargs = TargetConfigNormalizer().normalize_fields(self.kwargs)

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
        """Add one explicit request to this resolver."""
        if isinstance(sampleid, Mapping):
            raise TypeError(
                "`add_request` does not accept nested sample mappings. "
                "Use `ElementRequestNormalizer.normalize_inputs` or "
                "`resolve_elements` for nested parsing."
            )
        if request is not None:
            return request
        if isinstance(element_type, str):
            element_type = DataElementType(element_type)
        return cls(
            name=name,
            element_id=element_id,
            element_type=element_type,
            sampleid=sampleid,
            kwargs=dict(kwargs or {}),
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
        """Merge two requests. ``other`` takes precedence."""
        if other is None:
            other = ElementRequest()
        #
        request = ElementRequest(
            name=name or other.name or self.name,
            element_id=other.element_id or self.element_id,
            element_type=other.element_type or self.element_type,
            sampleid=other.sampleid or self.sampleid or sampleid,
            direct=self.direct or other.direct,
            kwargs={**self.kwargs, **other.kwargs},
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
    """Helper function to create an ElementRequest for a spatial layer.

    This function simplifies the creation of ElementRequest objects for spatial
    layers by allowing users to specify the element type, ID, sample ID, and
    name directly, along with any additional keyword arguments for the layer.

    Args:
        element_type: The type of data element (e.g., 'image', 'shapes').
        element_id: The specific ID of the element to plot.
        sampleid: The sample ID associated with the element.
        name: An optional name for the layer.
        **kwargs: Additional keyword arguments to include in the ElementRequest.
    """
    return ElementRequest.from_inputs(
        element_type=element_type,
        element_id=element_id,
        sampleid=sampleid,
        name=name,
        kwargs=kwargs,
    )


def images(*args, **kwargs) -> ElementRequest:
    """Helper function to create an ElementRequest for image layers."""
    return element(DataElementType.IMAGES, *args, **kwargs)


def shapes(*args, **kwargs) -> ElementRequest:
    """Helper function to create an ElementRequest for shapes layers."""
    return element(DataElementType.SHAPES, *args, **kwargs)


def points(*args, **kwargs) -> ElementRequest:
    """Helper function to create an ElementRequest for points layers."""
    return element(DataElementType.POINTS, *args, **kwargs)


def labels(*args, **kwargs) -> ElementRequest:
    """Helper function to create an ElementRequest for labels layers."""
    return element(DataElementType.LABELS, *args, **kwargs)


@dataclass(frozen=True)
class ResolvedCandidate:
    """Merged resolution candidate for one sample scope."""

    element_request: ElementRequest | None
    sample_request: ElementRequest | None
    request: ElementRequest


@dataclass
class ElementRequestSet:
    """Container for normalized sample and element resolution requests.

    Args:
        sample_base: Per-sample base configuration keyed by sample ID.
        sample_requests: Top-level sample-scope requests.
        element_requests: Global and sample-bound element requests.
        base_config: Resolver-level default configuration.
    """

    sample_base: dict[str | None, dict[str, Any]] = field(default_factory=dict)
    sample_requests: list[ElementRequest] = field(default_factory=list)
    element_requests: list[ElementRequest] = field(default_factory=list)
    base_config: dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def _request_key(
        request: ElementRequest,
    ) -> tuple[str | None, DataElementType | None]:
        return request.name, request.element_type

    @staticmethod
    def _element_types_match(
        element_request: ElementRequest,
        sample_request: ElementRequest,
    ) -> bool:
        """Check if requests are compatible based on element type."""
        element_type = element_request.element_type
        sample_type = sample_request.element_type
        return (
            element_type is None
            or sample_type is None
            or element_type == sample_type
        )

    @staticmethod
    def _merge_candidate(
        sampleid: str | None,
        name: str | None,
        element_request: ElementRequest | None,
        sample_request: ElementRequest | None,
    ) -> ElementRequest:
        """Merge matching element/sample requests into one selector."""
        if element_request is None and sample_request is None:
            raise RuntimeError("Expected at least one request.")
        base = element_request or ElementRequest(name=name)
        override = sample_request or ElementRequest(name=name)
        return base.merge(override, name=name, sampleid=sampleid)

    def _sample_requests_for_scope(
        self, sampleid: str | None
    ) -> list[ElementRequest]:
        """Return sample requests that apply to one sample scope."""
        return [
            s for s in self.sample_requests if s.applies_to_sample(sampleid)
        ]

    def _element_requests_for_scope(
        self,
        sampleid: str | None,
        element_type: DataElementType | None,
    ) -> list[ElementRequest]:
        """Return element requests that apply to one sample and type."""
        element_requests = [
            e for e in self.element_requests if e.applies_to_sample(sampleid)
        ]
        if element_type is None:
            return element_requests
        return [
            e
            for e in element_requests
            if e.element_type is None or e.element_type == element_type
        ]

    @staticmethod
    def _named_sample_requests(
        sample_requests: list[ElementRequest],
    ) -> list[ElementRequest]:
        """Return sample-scoped explicit element requests."""
        return [
            s
            for s in sample_requests
            if s.name is not None or s.element_id is not None
        ]

    @staticmethod
    def _sample_default_request(
        sampleid: str | None,
        sample_requests: list[ElementRequest],
    ) -> ElementRequest | None:
        """Return one sample default request or raise on ambiguity."""
        sample_defaults = [
            s
            for s in sample_requests
            if s.name is None and s.element_id is None
        ]
        if len(sample_defaults) > 1:
            raise ValueError(
                f"Multiple sample-level default requests found for sample "
                f"{sampleid!r}: {sample_defaults}"
            )
        return sample_defaults[0] if sample_defaults else None

    def _find_matching_global_request(
        self,
        sample_request: ElementRequest,
        element_requests: list[ElementRequest],
    ) -> ElementRequest | None:
        """Find a compatible global request by name, then element id."""
        matches = [
            request
            for request in element_requests
            if request.name == sample_request.name
            and self._element_types_match(request, sample_request)
        ]
        if not matches:
            matches = [
                request
                for request in element_requests
                if request.element_id == sample_request.element_id
                and self._element_types_match(request, sample_request)
            ]
        if len(matches) > 1:
            raise ValueError(
                "Multiple global element requests match sample request "
                f"{sample_request}: {matches}"
            )
        return next(iter(matches), None)

    def _with_missing_type_defaults(
        self,
        sampleid: str | None,
        candidates: list[ResolvedCandidate],
        sample_default: ElementRequest | None,
        element_type: DataElementType | None,
    ) -> list[ResolvedCandidate]:
        """Add default per-type candidates missing from the candidate list."""
        for etype in ALL_ELEMENT_TYPES:
            if element_type is not None and etype != element_type:
                continue
            if not any(c.request.element_type == etype for c in candidates):
                merged = ElementRequest(element_type=etype, sampleid=sampleid)
                if sample_default is not None:
                    merged = sample_default.merge(merged)
                candidates.append(
                    ResolvedCandidate(
                        element_request=None,
                        sample_request=sample_default,
                        request=merged,
                    )
                )
        return candidates

    def requests_for_sample(
        self,
        sampleid: str | None,
        element_type: DataElementType | None = None,
    ) -> list[Self]:
        """Return merged element/sample requests for one sample scope."""
        sample_requests = self._sample_requests_for_scope(sampleid)
        element_requests = self._element_requests_for_scope(
            sampleid, element_type
        )

        named_sample_requests = self._named_sample_requests(sample_requests)
        sample_default = self._sample_default_request(sampleid, sample_requests)

        candidates: list[ResolvedCandidate] = []
        used_element_keys: set[tuple[str | None, DataElementType | None]] = (
            set()
        )

        for sample_request in named_sample_requests:
            global_request = self._find_matching_global_request(
                sample_request, element_requests
            )
            merged = self._merge_candidate(
                sampleid=sampleid,
                name=sample_request.name,
                element_request=global_request,
                sample_request=sample_request,
            )
            candidates.append(
                ResolvedCandidate(global_request, sample_request, merged)
            )
            if global_request is not None:
                used_element_keys.add(self._request_key(global_request))

        for element_request in element_requests:
            if self._request_key(element_request) in used_element_keys:
                continue
            merged = element_request.merge(sample_default, sampleid=sampleid)
            candidates.append(
                ResolvedCandidate(
                    element_request=element_request,
                    sample_request=sample_default,
                    request=merged,
                )
            )

        return self._with_missing_type_defaults(
            sampleid=sampleid,
            candidates=candidates,
            sample_default=sample_default,
            element_type=element_type,
        )

    def extend(self, other: Self) -> None:
        """Merge another request set into this one.

        Later non-``None`` values override earlier values for shared config
        keys.
        """
        for sampleid, config in other.sample_base.items():
            out = dict(self.sample_base.get(sampleid, {}))
            out = {
                **out,
                **{
                    key: value
                    for key, value in config.items()
                    if value is not None
                },
            }
            self.sample_base[sampleid] = out

        self.sample_requests.extend(other.sample_requests)
        self.element_requests.extend(other.element_requests)

        for key, value in other.base_config.items():
            if value is not None:
                self.base_config[key] = value

    def copy(self) -> Self:
        """Return a shallow copy of this request set."""
        return ElementRequestSet(
            sample_base={k: dict(v) for k, v in self.sample_base.items()},
            sample_requests=list(self.sample_requests),
            element_requests=list(self.element_requests),
            base_config=dict(self.base_config),
        )

    def sample_scopes(self) -> list[str | None]:
        """Return deterministic sample scopes implied by the request set."""
        samples = {
            r.sampleid for r in self.sample_requests if r.sampleid is not None
        }
        samples.update(
            {
                r.sampleid
                for r in self.element_requests
                if r.sampleid is not None
            }
        )
        if not samples:
            return [None]
        return sorted(samples)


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


ELEMENT_PROPERTY_REGISTRY = {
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

    element_id is the actual resolved sdata key.
    requested_element_id preserves the original requested selector.
    """

    name: str
    element_id: str
    element_type: DataElementType
    sampleid: str | None = None
    kwargs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate that this element config has required fields."""
        self._validate()

    def _repr_pretty_(self, p, cycle):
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
    def _repr_skip(self) -> set[str]:
        return {
            *self._context,
            "element_id",
            "sampleid",
            "name",
            "kwargs",
            "element_type",
        }

    @property
    def alias(self) -> str:
        """Return a stable logical layer identifier for this element."""
        return self.name or self.element_id

    @classmethod
    def from_request(
        cls,
        element_id: str,
        element_type: DataElementType,
        request: ElementRequest,
        **kwargs: Mapping[str, Any],
    ) -> Self:
        """Construct an element from a resolved element ID and type."""
        fld_kwargs = _parse_dataclass_fields(cls, kwargs)
        return cls(
            name=request.name,
            element_id=element_id,
            element_type=element_type,
            sampleid=request.sampleid,
            **fld_kwargs,
        )

    @classmethod
    def from_inputs(cls, **kwargs) -> Self:
        """Factory method to create an instance from user inputs."""
        fld_kwargs = _parse_dataclass_fields(cls, kwargs)
        return cls(**fld_kwargs)

    def _validate(self) -> None:
        """Validate that this element config has required fields."""
        if self.element_type not in DataElementType:
            raise ValueError(
                f"Invalid element type {self.element_type!r} for element "
                f"{self.name!r} with ID {self.element_id!r}."
            )


class SpatialContext:
    """Final shared/default spatial context after element resolution.

    Element-specific overrides should live on the config. Shared defaults live
    here.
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
        sdata,
        elements: Sequence[BaseElement],
        context: Self,
    ) -> Self:
        """Finalize shared context after elements are resolved.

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
    """Config for spatial elements with shared spatial-context args."""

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
    """Specification for raster-based elements."""

    scale: int | str | None = None


@dataclass(repr=False)
class ImagesElement(RasterElement):
    """Specification for image-based elements."""

    channels: str | int | Sequence[str | int] | None = None


@dataclass(repr=False)
class LabelsElement(RasterElement):
    """Specification for label-based elements."""


@dataclass(repr=False)
class ShapesElement(SpatialElement):
    """Specification for shape-based elements."""

    column: Mapping[str, TargetConfig] | None = None
    groups: Mapping[str, TargetConfig] | None = None
    table_name: str | None = None
    instance_key: str | None = None


@dataclass(repr=False)
class PointsElement(SpatialElement):
    """Specification for point-based elements."""

    column: Mapping[str, TargetConfig] | None = None
    groups: Mapping[str, TargetConfig] | None = None
    table_name: str | None = None
    instance_key: str | tuple[str, str] | None = None


@dataclass(repr=False)
class TablesElement(BaseElement):
    """Specification for table-based elements."""

    column: Mapping[str, TargetConfig] | None = None
    groups: Mapping[str, TargetConfig] | None = None
    layer_name: str | None = None
    dtype: str | None = None

    def validate_dtype(self, table: AnnData) -> None:
        """Validate that the resolved data key has an appropriate dtype."""
        if self.dtype is None:
            return True
        keys = get_sidus_keys(table)
        return self.dtype == keys[0]


ELEMENT_CONFIG_CLASSES = {
    DataElementType.IMAGES: ImagesElement,
    DataElementType.LABELS: LabelsElement,
    DataElementType.SHAPES: ShapesElement,
    DataElementType.POINTS: PointsElement,
    DataElementType.TABLES: TablesElement,
}

ELEMENT_CONFIG_FIELDS = {
    DataElementType.TABLES: ["dtype", "layer_name"],
    DataElementType.SHAPES: ["instance_key"],
    DataElementType.POINTS: ["instance_key"],
    DataElementType.IMAGES: ["channels", "scale"],
    DataElementType.LABELS: ["scale"],
}
