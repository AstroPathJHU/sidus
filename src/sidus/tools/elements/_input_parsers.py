"""Helper classes for normalizing element inputs during element resolution."""

from collections.abc import Mapping, Sequence
from typing import Any, TypeAlias

import dask.dataframe as dd
from anndata import AnnData
from geopandas import GeoDataFrame
from spatialdata import SpatialData
from xarray import DataArray, DataTree

from sidus.logging.warnings import _suppress_spatialdata_warnings
from sidus.shared._docs import _docstring
from sidus.shared._types import ElementType
from sidus.shared.utils._utils import _is_seq
from sidus.tools.elements._elements import (
    DataElementType,
    ElementRequest,
    SpatialContext,
)
from sidus.tools.elements._query_config import QueryConfigNormalizer
from sidus.tools.elements._request_set import ElementRequestSet

ElementInputTypes: TypeAlias = (
    str
    | int
    | Sequence[str | int | Mapping[str, Any] | ElementRequest]
    | Mapping[str, Any]
)
AllElementInputTypes: TypeAlias = (
    str
    | int
    | ElementRequest
    | ElementType
    | Sequence[
        str | int | Mapping[str, Any] | ElementRequest | ElementType | None
    ]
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
        data: ElementType,
        context: SpatialContext,
        element_ids: dict[DataElementType, Any],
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
        if element_ids[element_type] is not None:
            msg = (
                f"Received data of type {type(data).__name__}, which "
                f"matches element type {element_type!r}, but an "
                f"element id was also provided for that type: "
                f"{element_ids[element_type]!r}. Both cannot be provided "
                "at the same time."
            )
            raise ValueError(msg)
        #
        element_ids[element_type] = data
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
            zip(
                DataElementType,
                [images, labels, shapes, points, tables],
                strict=True,
            )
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
    """

    def __init__(
        self,
        sdata: SpatialData | None = None,
        element_type: (
            DataElementType | str | list[DataElementType | str] | None
        ) = None,
        context: SpatialContext | None = None,
    ) -> None:
        self.sdata = SpatialData() if sdata is None else sdata
        self.element_type = DataElementType.parse(element_type)
        context = SpatialContext() if context is None else context
        self._coordinate_system = context.coordinate_system

    @staticmethod
    def _parse_configs(
        value: AllElementInputTypes | None,
    ) -> tuple[dict[str | int | None, Any], bool]:
        """Parse one config input into keyed values.

        Mapping inputs preserve their keys as request names. Sequence inputs are
        enumerated and marked as non-mapping input so scalar values can become
        their own request names. Scalar, direct-element, and ``None`` inputs are
        represented as a single unnamed config.
        """
        if _is_seq(value):
            return dict(enumerate(value)), False
        if isinstance(value, Mapping) and not isinstance(value, DataTree):
            return dict(value), True
        return {None: value}, True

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
        """
        configs, use_keys = self._parse_configs(value)
        return [
            ElementRequest.parse(
                element_type=element_type or self.element_type,
                element=val,
                sampleid=sampleid,
                name=key,
                sdata=self.sdata,
                coordinate_system=self._coordinate_system,
                use_keys=use_keys,
            )
            for key, val in configs.items()
        ]

    def _normalize_sample_mappings(
        self, value: Mapping[str | int, Mapping[str, Any] | Any | None]
    ) -> tuple[dict[str | int, QueryConfigNormalizer], list[ElementRequest]]:
        """Normalize sample-keyed configs into base configs and requests.

        Non-``None`` sample keys are normalized to strings so per-sample base
        configs use the same keys as :attr:`~.ElementRequest.sampleid`.
        """
        #
        sample_configs = {}
        sample_elements = []
        #
        for sampleid, config in value.items():
            pconf = {} if config is None else config
            #
            if isinstance(pconf, Mapping) and not isinstance(pconf, DataTree):
                pconf = dict(pconf)
                elements = pconf.pop("elements", None)
                sample_base = QueryConfigNormalizer.normalize(pconf)
            else:
                elements = pconf
                sample_base = QueryConfigNormalizer()
            #
            sample = sampleid if sampleid is None else str(sampleid)
            #
            sample_element = self.normalize(elements, sampleid=sample)
            sample_configs[sample] = sample_base
            sample_elements.extend(sample_element)
        #
        return sample_configs, sample_elements

    def normalize_samples(
        self,
        value: ElementInputTypes | None,
    ) -> tuple[dict[str, QueryConfigNormalizer], list[ElementRequest]]:
        """Normalize sample configs into base configs and element requests.

        Args:
            value: ``None``, one sample ID, a sequence of sample IDs, a mapping
                from sample IDs to configs, or a sequence of element configs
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
        if isinstance(value, Mapping) and not isinstance(value, DataTree):
            return self._normalize_sample_mappings(value)
        #
        value = [value] if isinstance(value, str | int) else value
        #
        if not _is_seq(value):
            msg = (
                "Sample configs must be a mapping, string, int, list/tuple, "
                f"or None; got {type(value).__name__}."
            )
            raise TypeError(msg)
        #
        if all(isinstance(v, str | int) for v in value):
            return self._normalize_sample_mappings(dict.fromkeys(value, None))
        #
        normalized_elements = self.normalize(value)
        if all(r.sampleid is not None for r in normalized_elements):
            return {}, normalized_elements
        #
        msg = (
            "When sampleids are provided as a list/tuple of "
            "mappings, each entry must have a sampleid specified "
            "in the mapping or as a top-level key; found no "
            "sampleid values in the provided configs."
        )
        raise ValueError(msg)

    def normalize_elements(
        self, value: Mapping[DataElementType, Any] | Mapping[str, Any] | None
    ) -> list[ElementRequest]:
        """Normalize explicit element configs.

        Element configs are keyed by :class:`~.DataElementType` after
        :class:`~._ElementInputParser` parsing. Requests for inactive element
        types are ignored when this normalizer has an active element-type
        filter.
        """
        if value is None:
            return []
        # This is parsed by the ElementInputParser to a dict
        # of {element_type: input requests}.
        elements_to_parse = {
            k: v
            for k, v in value.items()
            if (v is not None and DataElementType.is_type(k, self.element_type))
        }
        return [
            r
            for k, val in elements_to_parse.items()
            for r in self.normalize(val, element_type=k)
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
        sample_base, sample = self.normalize_samples(sampleid)
        element = self.normalize_elements(element_ids)
        base_config = QueryConfigNormalizer.normalize(kwargs)
        #
        return ElementRequestSet(sample, element, sample_base, base_config)


@_docstring.interpd
def build_element_requests(
    data: SpatialData | ElementType | None,
    sampleid: (
        str | Mapping[str, Any] | list[str | Mapping[str, Any]] | None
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
    **kwargs,
) -> tuple[SpatialData, ElementRequestSet, SpatialContext]:
    """Normalize raw resolver inputs into request objects without resolving.

    Args:
        %{data}s
        %{sampleid}s
        %{element_type}s
        %{images}s
        %{labels}s
        %{shapes}s
        %{points}s
        %{tables}s
        %{coordinate_system}s
        %{bbox}s
        %{column}s
        %{groups}s

    Returns:
        The normalized :class:`~spatialdata.SpatialData`, unresolved
        :class:`~.ElementRequestSet`, and requested :class:`~.SpatialContext`.
        Direct element inputs are registered into the normalized container by
        the request normalizer.
    """
    context_request = SpatialContext(
        bbox=bbox, coordinate_system=coordinate_system
    )
    #
    sdata, element_ids = _ElementInputParser.parse_input_data(
        data, context_request, images, labels, shapes, points, tables
    )
    #
    normalizer = ElementRequestNormalizer(sdata, element_type, context_request)
    request_set = normalizer.normalize_inputs(sampleid, element_ids, **kwargs)
    #
    return normalizer.sdata, request_set, context_request
