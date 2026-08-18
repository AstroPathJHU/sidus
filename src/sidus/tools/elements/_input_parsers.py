"""Helper classes for normalizing element inputs during element resolution."""

from collections.abc import Mapping, Sequence
from typing import Any

import dask.dataframe as dd
from anndata import AnnData
from geopandas import GeoDataFrame
from spatialdata import SpatialData
from xarray import DataArray, DataTree

from sidus.logging.warnings import _suppress_spatialdata_warnings
from sidus.shared._types import ElementType
from sidus.tools.elements._elements import ElementRequest, SpatialContext
from sidus.tools.elements._request_set import ElementRequestSet
from sidus.tools.elements._types import DataElementType
from sidus.tools.query._query import QueryNormalizer
from sidus.utils._utils import _is_seq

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


class _ElementInputParser:
    """Parse raw resolver data inputs before request normalization.

    This parser separates container normalization from sample and element
    request normalization. It returns a :class:`~spatialdata.SpatialData`
    container plus a mapping of explicit element selectors keyed by
    :class:`~.DataElementType`.
    """

    @staticmethod
    def _parse_direct_element_input(
        data: ElementType, context: SpatialContext, element_ids: dict[DataElementType, Any]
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
            ValueError: If a direct element is provided with an explicit
                selector for the same element type.
        """
        if not DataElementType.is_data_element_type(data):
            msg = (
                "Expected data to be a SpatialData, AnnData, DataArray, "
                "DataTree, GeoDataFrame, or dask DataFrame; got "
                f"{type(data).__name__}."
            )
            raise TypeError(msg)
        #
        element_type = DataElementType.from_data(
            data, coordinate_system=context.coordinate_system
        )
        #
        elements = element_ids[element_type]
        if elements is None:
            element_ids[element_type] = data
        elif isinstance(elements, (str, int)):
            element_ids[element_type] = [elements, data]
        elif _is_seq(elements):
            element_ids[element_type] = [*elements, data]
        elif isinstance(elements, Mapping):
            msg = (
                f"Direct element input of type '{type(data).__name__}' "
                f"conflicts with explicit element type mapping for "
                f"'{element_type.value}' with element: '{elements}'. Add the "
                "element to the mapping with a unique key or remove "
                "the mapping to use the direct element input."
            )
            raise ValueError(msg)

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
            data: ``None``, a :class:`~spatialdata.SpatialData` container, or a
                direct element object such as an :class:`~xarray.DataArray`,
                :class:`~xarray.DataTree`, :class:`~geopandas.GeoDataFrame`,
                Dask dataframe, or :class:`~anndata.AnnData`.
            images: Image selectors, configs, or direct raster elements.
            labels: Label selectors, configs, or direct raster elements.
            shapes: Shape selectors, configs, or direct shape elements.
            points: Point selectors, configs, or direct point elements.
            tables: Table selectors, configs, or direct table elements.
            context: Spatial context used for coordinate-system filtering and
                direct element transform validation.

        Returns:
            A normalized container and element selector mapping keyed by
            :class:`~.DataElementType`. ``None`` data becomes an empty
            :class:`~spatialdata.SpatialData`. Direct ``data`` values are moved
            into the matching element selector slot.

        Raises:
            TypeError: If ``data`` is neither ``None`` nor a supported
                container/direct element object.
            ValueError: If direct ``data`` duplicates an explicit selector for
                the same element type.

        """
        element_ids = dict(
            zip(DataElementType, [images, labels, shapes, points, tables], strict=True)
        )
        #
        if (
            isinstance(data, SpatialData)
            and context.coordinate_system is not None
            and context.coordinate_system is not False
        ):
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
        return cls._parse_direct_element_input(data, context, element_ids)


class ElementRequestNormalizer:
    """Normalize sample/element named configs and register direct elements.

    This helper normalizes raw sample IDs, sample mappings, element selectors,
    and nested element configs into :class:`~.ElementRequest` objects. Direct
    element objects are registered into ``sdata`` with generated keys, so this
    helper mutates the provided :class:`~spatialdata.SpatialData` instance.
    When ``sdata`` is omitted, an empty container is created.

    The normalization is performed here as follows:
        - Samples as scalars or lists of scalars are take to be sampleids.
        - Samples not passed as scalars must be passed as mappings or
          lists of mappings. The mappings should have a `sampleid` and an `elements` key;
          And the `elements` key should contain a mapping of element types to element configs.
        - Element selectors are normalized to a mapping of element types to
          element configs and then flattened into a list of
          :class:`~.ElementRequest` objects.
        - Direct element objects can be passed in either case to the ``element_id``
          argument.
    """

    UNSUPPORTED_SAMPLE_REQUEST = (
        "Unsupported sample request input: '%s' of type '%s'. Sample inputs "
        "must be mappings, strings, ints, a list/tuple, or None. Mapping "
        "input must be keyed by 'sampleid' or contain a 'sampleid' "
        "field. Element selection and element specific parameters should "
        "nested under an `elements` key. If sampleids are provided as a "
        "list/tuple of mappings, each entry must be in the mapping format."
    )

    def __init__(
        self,
        sdata: SpatialData | None = None,
        element_type: DataElementType | str | list[DataElementType | str] | None = None,
        context: SpatialContext | None = None,
    ) -> None:
        self.sdata = SpatialData() if sdata is None else sdata
        self.element_type = DataElementType.parse(element_type)
        context = SpatialContext() if context is None else context
        self._coordinate_system = context.coordinate_system

    @staticmethod
    def _is_mapping(value: Any) -> bool:
        """Return True if the input is a mapping, excludes DataTree."""
        return isinstance(value, Mapping) and not isinstance(value, DataTree)

    def normalize(
        self,
        value: AllElementInputTypes | None,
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
        """
        use_keys = not _is_seq(value)
        configs = dict(enumerate(value)) if _is_seq(value) else value
        configs = dict(configs) if self._is_mapping(configs) else {None: configs}
        #
        element_type = self.element_type if element_type is None else element_type
        return [
            ElementRequest(
                element_type=element_type,
                element_id=val,
                sampleid=sampleid,
                name=key,
                sdata=self.sdata,
                coordinate_system=self._coordinate_system,
                use_keys=use_keys,
            )
            for key, val in configs.items()
        ]

    def _normalize_samples(
        self, value: ElementInputTypes | None
    ) -> tuple[dict[str, QueryNormalizer], list[ElementRequest]]:
        """Normalize sample configs into base configs and element requests.

        Args:
            value: ``None``, one sample ID, a sequence of sample IDs, a mapping
                from sample IDs to configs, or a sequence of configs
                that each include sample ID context.

        Returns:
            Per-sample base configs keyed by normalized sample IDs and
            sample-scoped element requests.

        Raises:
            TypeError: If ``value`` is not one of the accepted sample config
                shapes.
            ValueError: If list-style mapping configs do not provide sample IDs.
        """
        if value is None:
            return {}, []
        #
        sample_elements: list[ElementRequest] = []
        sample_configs = {}
        #
        value = [value] if isinstance(value, str | int) else value
        if _is_seq(value):
            sample_mappings = []
            for entry in value:
                if not self._is_mapping(entry):
                    continue
                config = dict(entry)
                sample = config.pop("sampleid", None)
                if sample is None:
                    base = (entry, type(entry).__name__)
                    raise ValueError(self.UNSUPPORTED_SAMPLE_REQUEST % base)
                sample_mappings.append((sample, config))
            #
            # a list of ElementRequest objects or ElementTypes
            #
            other = [
                v for v in value if not isinstance(v, str | int) and not self._is_mapping(v)
            ]
            sample_elements = self.normalize(other)
            s = {r.sampleid for r in sample_elements if r.sampleid is not None}
            sample_configs = {sid: QueryNormalizer() for sid in s}
            #
            # scalars are used as sample keys for the sample configs
            #
            value = {v: None for v in value if isinstance(v, str | int)}
            value.update(sample_mappings)
        #
        if not value:
            return {}, sample_elements
        # normalized to dict at this point, but check for mapping to be safe
        if not self._is_mapping(value):
            base = (value, type(value).__name__)
            raise ValueError(self.UNSUPPORTED_SAMPLE_REQUEST % base)
        #
        value = {k if k is None else str(k): v for k, v in value.items()}
        #
        for sample, config in value.items():
            pconf = {} if config is None else config
            conf = dict(pconf) if self._is_mapping(pconf) else pconf
            e = conf.pop("elements", None) if self._is_mapping(pconf) else conf
            sample_configs[sample] = QueryNormalizer.model_validate(conf)
            sample_elements.extend(self.normalize(e, sampleid=sample))
        #
        return sample_configs, sample_elements

    def _normalize_elements(
        self, value: Mapping[DataElementType, Any]
    ) -> list[ElementRequest]:
        """Normalize explicit element configs.

        Element configs are keyed by :class:`~.DataElementType` after
        :class:`~._ElementInputParser` parsing. Requests for inactive element
        types are ignored when this normalizer has an active element-type
        filter.
        """
        return [
            r
            for k, v in value.items()
            if (v is not None and DataElementType.is_type(k, self.element_type))
            for r in self.normalize(v, element_type=k)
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
            An :class:`~.ElementRequestSet` containing normalized sample base
            configs, sample requests, element requests, and resolver defaults.
        """
        sample_base, sample = self._normalize_samples(sampleid)
        #
        if any(r.sampleid is None for r in sample):
            base = (sampleid, type(sampleid).__name__)
            raise ValueError(self.UNSUPPORTED_SAMPLE_REQUEST % base)
        #
        e = [] if element_ids is None else self._normalize_elements(element_ids)
        base = QueryNormalizer.model_validate(kwargs)
        #
        return ElementRequestSet(
            sample=sample, element=e, sample_base=sample_base, base_config=base
        )


def build_element_requests(
    data: SpatialData | ElementType | None,
    sampleid: str | Mapping[str, Any] | list[str | Mapping[str, Any]] | None = None,
    *,
    images: str | list | Mapping[str, Any] | DataArray | DataTree | None = None,
    labels: str | list | Mapping[str, Any] | DataArray | DataTree | None = None,
    shapes: str | list | Mapping[str, Any] | GeoDataFrame | None = None,
    points: str | list | Mapping[str, Any] | dd.DataFrame | None = None,
    tables: str | list | Mapping[str, Any] | AnnData | None = None,
    element_type: DataElementType | str | None = None,
    coordinate_system: str | bool | None = None,
    bbox: tuple | None = None,
    **kwargs,
) -> tuple[SpatialData, ElementRequestSet, SpatialContext]:
    """Normalize raw resolver inputs into request objects without resolving.

    Args:
        data: The input data to normalize. This can be a :class:`~spatialdata.SpatialData`
            instance or any direct element object such as an :class:`~xarray.DataArray`.
            The input data is placed into a normalized :class:`~spatialdata.SpatialData`
            container, and any direct element objects are registered into the container
            with generated keys.
        sampleid: Sample selection/configuration input. See
            :class:`~.ElementRequestNormalizer` for details.
        images: Image selectors, configs, or direct raster elements.
        labels: Label selectors, configs, or direct raster elements.
        shapes: Shape selectors, configs, or direct shape elements.
        points: Point selectors, configs, or direct point elements.
        tables: Table selectors, configs, or direct table elements.
        element_type: Optional element type from the surrounding context.
        coordinate_system: Optional coordinate system for the requests.
        bbox: Optional bounding box for the requests.
        column: Optional column selection for the requests.
        where: Optional where clause for the requests.
        **kwargs: Additional keyword arguments for the requests.

    Returns:
        The normalized :class:`~spatialdata.SpatialData`, unresolved
        :class:`~.ElementRequestSet`, and requested :class:`~.SpatialContext`.
        Direct element inputs are registered into the normalized container by
        the request normalizer.
    """
    context_request = SpatialContext(bbox=bbox, coordinate_system=coordinate_system)
    #
    sdata, element_ids = _ElementInputParser.parse_input_data(
        data, context_request, images, labels, shapes, points, tables
    )
    #
    normalizer = ElementRequestNormalizer(sdata, element_type, context_request)
    request_set = normalizer.normalize_inputs(sampleid, element_ids, **kwargs)
    #
    return normalizer.sdata, request_set, context_request
