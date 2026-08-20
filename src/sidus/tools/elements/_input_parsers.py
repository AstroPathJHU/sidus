"""Helper classes for normalizing element inputs during element resolution."""

from collections.abc import Collection, Mapping, Sequence
from typing import Any

import dask.dataframe as dd
from anndata import AnnData
from geopandas import GeoDataFrame
from spatialdata import SpatialData
from xarray import DataArray, DataTree

from sidus.logging.exceptions import SidusTypeError
from sidus.logging.warnings import _suppress_spatialdata_warnings
from sidus.shared._types import ElementType
from sidus.tools.elements._elements import (
    DirectElementRequest,
    ElementRequest,
    SpatialContext,
    is_direct_element_input,
)
from sidus.tools.elements._request_set import ElementRequestSet
from sidus.tools.elements._types import ELEMENT_PROPERTY_REGISTRY, DataElementType
from sidus.tools.query._query import Query, QueryNormalizer
from sidus.utils._utils import _as_list, _is_seq

type ElementInputTypes = (
    str | int | Sequence[str | int | Mapping[str, Any] | ElementRequest] | Mapping[str, Any]
)
type AllElementInputTypes = (
    str
    | int
    | ElementRequest
    | ElementType
    | Sequence[str | int | Mapping[str, Any] | ElementRequest | ElementType | None]
    | Mapping[str, Any]
)


def validate_element_properties(
    config: ElementRequest | Mapping[str, Any] | None,
    element_type: DataElementType | str | None = None,
    *,
    allow_extras: bool | Collection[str] = False,
) -> None:
    """Validate that config keys are supported element properties or query keys.

    Args:
        config: ElementRequest, raw, or normalized configuration mapping to validate.
            Keys must be in :data:`~.ELEMENT_PROPERTY_REGISTRY` or
            :attr:`~.Query.QUERY_KEYS`. ``None`` is treated as empty.
        element_type: Optional element type used for error context.
        allow_extras: Permit keys outside the supported set. ``False`` raises
            for unknown keys, ``True`` skips the check entirely, and a
            collection of names allows those keys in addition to the
            supported set.

    Raises:
        ValueError: If any key is not a supported element property, query key,
            or allowed extra.
    """
    if isinstance(config, ElementRequest):
        element_type, config = config.element_type, config.kwargs.base_config
    if allow_extras is True:
        return
    extras = frozenset() if allow_extras is False else frozenset(allow_extras)
    invalid = sorted(
        key
        for key in (config or {})
        if key not in ELEMENT_PROPERTY_REGISTRY
        and key not in Query.QUERY_KEYS
        and key not in extras
    )
    if invalid:
        context = "" if element_type is None else f" for element type '{element_type}'"
        msg = f"Invalid element properties: {', '.join(invalid)}{context}."
        raise ValueError(msg)


class _InputParser:
    """Parse raw resolver data inputs before request normalization.

    This parser separates container normalization from sample and element
    request normalization. It returns a :class:`~spatialdata.SpatialData`
    container plus a mapping of explicit element selectors keyed by
    :class:`~.DataElementType`.
    """

    @staticmethod
    def is_mapping(value: Any) -> bool:
        """Return True if the input is a mapping, excludes DataTree."""
        return isinstance(value, Mapping) and not isinstance(value, DataTree)

    @staticmethod
    def _parse_direct_element_input(
        data: ElementType, element_ids: dict[DataElementType, Any]
    ) -> tuple[SpatialData, dict[DataElementType, Any]]:
        """Return an empty container and direct-element request mapping.

        Direct element inputs are stored in the element-id mapping for the
        inferred :class:`~.DataElementType`. The returned
        :class:`~spatialdata.SpatialData` is empty because registration
        happens in :class:`~.ElementRequestNormalizer` where other possible
        direct elements are also registered.

        Args:
            data: Direct element object to normalize.
            context: Spatial context used for transform validation.
            element_ids: Explicit element selectors keyed by element type.

        Returns:
            An empty container and updated element-id mapping.

        Raises:
            TypeError: If ``data`` is not a supported direct element object.
            ValueError: If an explicit mapping selector already exists for
                the same element type.
        """
        if not isinstance(data, ElementType):
            argname = "data"
            msg = "SpatialData, AnnData, DataArray, DataTree, GeoDataFrame, or dask DataFrame"
            raise SidusTypeError(argname, msg, data)
        #
        element_type = DataElementType.from_data(data)
        elements = element_ids[element_type]
        if _InputParser.is_mapping(elements):
            msg = (
                f"Direct element input of type '{type(data).__name__}' passed but an "
                f"explicit mapping already exists for element type '{element_type}'. "
                "Add the element to the mapping with a unique key or remove the mapping to "
                f"use the direct element input. Input {elements=!r}."
            )
            raise ValueError(msg)
        element_ids[element_type] = data if elements is None else [*_as_list(elements), data]
        return SpatialData(), element_ids

    @classmethod
    def parse_input_data(
        cls,
        data: SpatialData | ElementType | None,
        context: SpatialContext,
        images: ElementInputTypes | DataArray | DataTree | None = None,
        labels: ElementInputTypes | DataArray | DataTree | None = None,
        shapes: ElementInputTypes | GeoDataFrame | None = None,
        points: ElementInputTypes | dd.DataFrame | None = None,
        tables: ElementInputTypes | AnnData | None = None,
    ) -> tuple[SpatialData, dict[DataElementType, Any]]:
        """Parse input data and explicit element identifiers into one payload.

        Args:
            data: A :class:`~spatialdata.SpatialData` instance, any of the elements it
                allows, such as an :class:`~xarray.DataArray`, or ``None``.
            context: Spatial context used for coordinate-system filtering.
            images: Image selectors, configs, or direct raster elements.
            labels: Label selectors, configs, or direct raster elements.
            shapes: Shape selectors, configs, or direct shape elements.
            points: Point selectors, configs, or direct point elements.
            tables: Table selectors, configs, or direct table elements.

        Returns:
            A normalized container and element selector mapping keyed by the element
            type. ``None`` becomes an empty :class:`~spatialdata.SpatialData`.
            Elements passed to ``data`` are appended to any existing scalar or list
            selector for the matching element type.

        Raises:
            TypeError: If ``data`` is neither ``None`` nor a supported container/
                element instance.

        """
        element_ids = dict(
            zip(DataElementType, [images, labels, shapes, points, tables], strict=True)
        )
        #
        if isinstance(data, SpatialData) and isinstance(context.coordinate_system, str):
            with _suppress_spatialdata_warnings():
                data = data.filter_by_coordinate_system(
                    context.coordinate_system, filter_tables=False
                )
        #
        data = SpatialData() if data is None else data
        #
        if isinstance(data, SpatialData):
            return data, element_ids
        #
        return cls._parse_direct_element_input(data, element_ids)


class ElementRequestNormalizer:
    """Normalize sample/element named configs and register direct elements.

    This helper normalizes raw sample IDs, sample mappings, element selectors,
    and nested element configs into :class:`~.ElementRequest` instances. Direct
    element instances are registered into ``sdata`` with generated keys, so this
    helper mutates the provided :class:`~spatialdata.SpatialData` instance.
    When ``sdata`` is omitted, an empty container is created and used.

    The normalization is performed here as follows:
        - Samples as scalars or lists of scalars are take to be sampleids.
        - Samples not passed as scalars must be passed as mappings or lists. The mappings
          should have a `sampleid` and an `elements` key; the `elements` key should
          contain a mapping of element types to element configs.
        - Element selectors are normalized to a mapping of element types to element configs
          and then flattened into a list of :class:`~.ElementRequest` instances.
        - Direct element instances can be passed in either case to the `element_id` argument.
    """

    UNSUPPORTED_SAMPLE_REQUEST = (
        "mappings, strings, ints, a list/tuple, or None. Mapping "
        "input must be keyed by 'sampleid' or contain a 'sampleid' "
        "field. Element selection and element specific parameters should "
        "nested under an `elements` key. If sampleids are provided as a "
        "list/tuple of mappings, each entry must be in the mapping format"
    )

    def __init__(
        self,
        sdata: SpatialData | None = None,
        element_type: DataElementType | str | list[DataElementType | str] | None = None,
        context: SpatialContext | None = None,
        *,
        allow_extras: bool | Collection[str] = False,
    ) -> None:
        self.sdata = SpatialData() if sdata is None else sdata
        self.element_type = DataElementType.parse(element_type)
        context = SpatialContext() if context is None else context
        self._coordinate_system = context.coordinate_system
        self._allow_extras = allow_extras

    def _normalize_request(
        self,
        element: ElementType | Mapping | str | int | None = None,
        element_type: DataElementType | str | None = None,
        sampleid: str | None = None,
        name: str | int | None = None,
        *,
        use_keys: bool = False,
    ) -> ElementRequest | DirectElementRequest:
        """Normalize a single element input into an element request."""
        if isinstance(element, DirectElementRequest):
            return element.with_context(
                sampleid=sampleid, name=name, coordinate_system=self._coordinate_system
            )
        if is_direct_element_input(element):
            return DirectElementRequest(
                element_type=element_type,
                element=element,
                sampleid=sampleid,
                name=name,
                coordinate_system=self._coordinate_system,
            )
        return ElementRequest(
            element_type=element_type,
            element_id=element,
            sampleid=sampleid,
            name=name,
            use_keys=use_keys,
        )

    def normalize(
        self,
        value: AllElementInputTypes | None = None,
        element_type: DataElementType | str | None = None,
        sampleid: str | None = None,
    ) -> list[ElementRequest]:
        """Normalize sample/element-like input to element requests.

        Args:
            value: Scalar selector, mapping config, existing request, direct
                element, sequence of configs, or ``None``.
            element_type: Optional element type from the surrounding context.
            sampleid: Optional sample scope applied to parsed requests.

        Returns:
            Normalized element requests. Direct elements are registered into
            ``sdata`` and returned as direct requests.

        Key resolution:
            - Mapping or a sequence of mapping inputs preserve their
              primary input key or from a 'name' field.
            - Scalar inputs (int, str) are converted to sequences.
            - Sequence inputs (int, str) are represented as their
              own request names based on their index.
            - Direct-element input are registered into ``sdata`` and
              returned as direct requests with a serialized name based
              on their element type, sampleid and name fields if provided.

        Raises:
            ValueError: If built request configs contain unsupported element
                properties (see ``allow_extras`` on this normalizer).
        """
        use_keys = not _is_seq(value)
        configs = dict(enumerate(value)) if not use_keys else value
        configs = dict(configs) if _InputParser.is_mapping(configs) else {None: configs}
        element_type = self.element_type if element_type is None else element_type
        e = [
            self._normalize_request(val, element_type, sampleid, key, use_keys=use_keys)
            for key, val in configs.items()
        ]
        out = [r.request if isinstance(r, DirectElementRequest) else r for r in e]
        _ = [validate_element_properties(r, allow_extras=self._allow_extras) for r in out]
        _ = [r.register(self.sdata) for r in e if isinstance(r, DirectElementRequest)]
        return out

    def _normalize_samples_mapping(
        self, value: Mapping[str, Any]
    ) -> tuple[dict[str, QueryNormalizer], list[ElementRequest]]:
        """Normalize a mapping of sample configs into base configs and element requests.

        Must be mappings of sample IDs (str or int) as keys with optional config values
        """
        sample_element_configurations = {
            sample if sample is None else str(sample): (
                {}
                if configuration is None
                else (
                    dict(configuration)
                    if _InputParser.is_mapping(configuration)
                    else {"elements": configuration}
                )
            )
            for sample, configuration in value.items()
        }
        #
        sample_configs = {}
        sample_elements = []
        #
        for sample, configuration in sample_element_configurations.items():
            sample_elements.extend(
                self.normalize(configuration.pop("elements", None), sampleid=sample)
                if _InputParser.is_mapping(configuration)
                else self.normalize(sampleid=sample)
            )
            if _InputParser.is_mapping(configuration):
                validate_element_properties(configuration, allow_extras=self._allow_extras)
            sample_configs[sample] = QueryNormalizer.model_validate(configuration)
        return sample_configs, sample_elements

    def _normalize_samples(
        self, value: ElementInputTypes | None
    ) -> tuple[dict[str, QueryNormalizer], list[ElementRequest]]:
        """Normalize sample configs into base configs and element requests.

        Args:
            value: ``None``, one sample ID, a sequence of sample IDs, a mapping from sample
                IDs to configs, or a sequence of configs that each include sample ID context.

        Returns:
            Per-sample configurations keyed by sample ids and sample-element requests.

        Raises:
            TypeError: If ``value`` is not one of the accepted sample config shapes.
            ValueError: If list-style mapping configs do not provide sample IDs.
        """
        if value is None:
            return {}, []
        if _InputParser.is_mapping(value):
            return self._normalize_samples_mapping(value)
        value = [value] if isinstance(value, str | int | ElementRequest) else value
        out = [
            (
                ElementRequest(sampleid=sample, element_type=self.element_type)
                if isinstance(sample, str | int)
                else ElementRequest(element_id=sample, element_type=self.element_type)
            )
            for sample in value
        ]
        _ = [validate_element_properties(r, allow_extras=self._allow_extras) for r in out]
        if any(r.sampleid is None for r in out):
            argname = "sampleid"
            raise SidusTypeError(argname, self.UNSUPPORTED_SAMPLE_REQUEST, value)
        value = {sample.sampleid: QueryNormalizer() for sample in out}
        return value, out

    def _normalize_elements(
        self, value: Mapping[DataElementType, Any]
    ) -> list[ElementRequest]:
        """Normalize explicit element configs.

        Element configs are keyed by :class:`~.DataElementType` after :class:`~._InputParser`
        parsing. Requests for inactive element types are ignored with a set element-type
        filter on the normalizer.
        """
        return [
            normalized
            for k, v in value.items()
            if (v is not None and DataElementType.is_type(k, self.element_type))
            for normalized in self.normalize(v, element_type=k)
        ]

    def normalize_inputs(
        self,
        sampleid: ElementInputTypes | None,
        element_ids: Mapping[DataElementType, Any],
        **kwargs,
    ) -> ElementRequestSet:
        """Parse raw resolver inputs into an element request set.

        Args:
            sampleid: Raw sample selection/configuration input.
            element_ids: Element selectors keyed by element type.
            **kwargs: Resolver-level default configuration fields.

        Returns:
            An :class:`~.ElementRequestSet` containing normalized sample base configs,
            sample requests, element requests, and resolver defaults.

        Raises:
            ValueError: If default configuration keys are not supported element
                properties or query keys.
        """
        sample_base, sample = self._normalize_samples(sampleid)
        #
        if any(r.sampleid is None for r in sample):
            argname = "sampleid"
            raise SidusTypeError(argname, self.UNSUPPORTED_SAMPLE_REQUEST, sampleid)
        e = [] if element_ids is None else self._normalize_elements(element_ids)
        validate_element_properties(kwargs, allow_extras=self._allow_extras)
        base = QueryNormalizer.model_validate(kwargs)
        #
        return ElementRequestSet(
            sample=sample, element=e, sample_base=sample_base, base_config=base
        )


def build_element_requests(
    data: SpatialData | ElementType | None,
    sampleid: (
        str
        | int
        | ElementRequest
        | Mapping[str | int, Any]
        | list[str | int | ElementRequest]
        | None
    ) = None,
    *,
    images: str | list | Mapping[str, Any] | DataArray | DataTree | None = None,
    labels: str | list | Mapping[str, Any] | DataArray | DataTree | None = None,
    shapes: str | list | Mapping[str, Any] | GeoDataFrame | None = None,
    points: str | list | Mapping[str, Any] | dd.DataFrame | None = None,
    tables: str | list | Mapping[str, Any] | AnnData | None = None,
    element_type: DataElementType | str | None = None,
    coordinate_system: str | bool | None = None,
    bbox: tuple | None = None,
    allow_extras: bool | Collection[str] = False,
    **kwargs,
) -> tuple[SpatialData, ElementRequestSet, SpatialContext]:
    """Normalize raw resolver inputs into request objects without resolving.

    Args:
        data: The input data to normalize. This can be a :class:`~spatialdata.SpatialData`
            instance or any direct element object such as an :class:`~xarray.DataArray`.
            The input data is placed into a normalized :class:`~spatialdata.SpatialData`
            instance, and any direct element objects are registered into the instance.
        sampleid: Sample selection/configuration input, for details see
            :class:`~.ElementRequestNormalizer`.
        images: Image selectors, configs, or direct raster elements.
        labels: Label selectors, configs, or direct raster elements.
        shapes: Shape selectors, configs, or direct shape elements.
        points: Point selectors, configs, or direct point elements.
        tables: Table selectors, configs, or direct table elements.
        element_type: Optional element type from the surrounding context.
        coordinate_system: Optional coordinate system for the requests.
        bbox: Optional bounding box for the requests.
        allow_extras: Permit configuration keys outside the supported element
            properties and query keys. ``False`` raises for unknown keys,
            ``True`` skips the check entirely, and a collection of names allows
            those keys in addition to the supported set.
        column: Optional column selection for the requests.
        where: Optional where clause for the requests.
        **kwargs: Additional keyword arguments for the requests.

    Returns:
        The normalized :class:`~spatialdata.SpatialData`, unresolved
        :class:`~.ElementRequestSet`, and requested :class:`~.SpatialContext`.
        Direct element inputs are registered into the normalized by the element request.
    """
    context_request = SpatialContext(bbox=bbox, coordinate_system=coordinate_system)
    #
    sdata, element_ids = _InputParser.parse_input_data(
        data, context_request, images, labels, shapes, points, tables
    )
    #
    normalizer = ElementRequestNormalizer(
        sdata, element_type, context_request, allow_extras=allow_extras
    )
    request_set = normalizer.normalize_inputs(sampleid, element_ids, **kwargs)
    #
    return normalizer.sdata, request_set, context_request
