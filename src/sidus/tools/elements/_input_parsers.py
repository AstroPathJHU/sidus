"""Helper classes for normalizing element inputs during element resolution."""

from collections.abc import Mapping, Sequence
from typing import Any

import dask.dataframe as dd
from anndata import AnnData
from geopandas import GeoDataFrame
from spatialdata import SpatialData
from xarray import DataArray, DataTree

from sidus.logging.warnings import _suppress_spatialdata_warnings
from sidus.shared.utils._spatial import _validate_transform_attrs
from sidus.shared.utils._utils import _is_seq
from sidus.tools.elements._elements import (
    DataElementType,
    ElementRequest,
    SpatialContext,
)
from sidus.tools.elements._query_config import QueryConfigNormalizer
from sidus.tools.elements._request_set import ElementRequestSet


class _ElementInputParser:
    """Parse :class:`~.ElementHandler` inputs."""

    @staticmethod
    def _parse_direct_element_input(
        data, element_ids: Mapping[str, Any], context: SpatialContext
    ) -> tuple[SpatialData, dict[str, Any]]:
        """Return a SpatialData container and normalized element-id mapping."""
        if not isinstance(
            data, AnnData | DataArray | DataTree | dd.DataFrame | GeoDataFrame
        ):
            raise TypeError(
                f"Expected data to be a SpatialData, AnnData, DataArray, "
                f"DataTree, GeoDataFrame, or dask DataFrame; got "
                f"{type(data).__name__}."
            )
        #
        _validate_transform_attrs(data, context.coordinate_system)
        element_type = DataElementType.from_data(data)
        #
        if element_ids[element_type] is not None:
            raise ValueError(
                f"Received data of type {type(data).__name__}, which "
                f"matches element type {element_type!r}, but an "
                f"element id was also provided for that type: "
                f"{element_ids[element_type]!r}."
            )
        #
        element_ids[element_type] = data
        return SpatialData(), element_ids

    def parse_input_data(
        self,
        data: SpatialData | None,
        images: str | list | Mapping[str, Any] | DataArray | DataTree | None,
        labels: str | list | Mapping[str, Any] | DataArray | DataTree | None,
        shapes: str | list | Mapping[str, Any] | GeoDataFrame | None,
        points: str | list | Mapping[str, Any] | dd.DataFrame | None,
        tables: str | list | Mapping[str, Any] | AnnData | None,
        context: SpatialContext,
    ):
        """Parse input data and explicit element identifiers into one payload.

        This method handles the various ways that users can specify input data
        to element-resolving accessors

        Accepted element formats include:
            - A SpatialData object containing any combination of elements.
            - A direct element object (for example, an xarray DataArray).
            - Explicit element identifiers provided alongside a SpatialData.
        """
        element_ids = dict(
            zip(
                DataElementType,
                [images, labels, shapes, points, tables],
                strict=False,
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
        if data is None:
            data = SpatialData()
        #
        if isinstance(data, SpatialData):
            return data, element_ids
        #
        return self._parse_direct_element_input(data, element_ids, context)


class ElementRequestNormalizer:
    """Normalize sample/element named configs and register direct elements.

    This helper mutates the provided :class:`~spatialdata.SpatialData`
    instance when direct element objects are supplied in named configs.
    """

    def __init__(
        self,
        sdata: SpatialData | None = None,
        element_type: DataElementType | list[DataElementType] | None = None,
        context: SpatialContext | None = None,
    ):
        self.sdata = sdata or SpatialData()
        self.element_type = DataElementType.normalize_to_list(element_type)
        if context is None:
            context = SpatialContext()
        self._coordinate_system = context.coordinate_system

    @staticmethod
    def _direct_element_key(
        element_type: DataElementType | None,
        sampleid: str | None = None,
        key: str | int | None = None,
    ) -> str:
        """Build a stable key for a direct element assignment."""
        key = "0" if key is None else key
        key = str(key)
        element_type = "samples" if element_type is None else element_type
        #
        if not key.endswith(f"_{element_type}"):
            key = f"{key}_{element_type}"

        sampleid = sampleid if sampleid is not None else "input"
        return f"{sampleid}_{key}"

    def is_direct_element(
        self, value: Any, element_type: DataElementType | None = None
    ) -> bool:
        """Return ``True`` when ``value`` is a direct spatial element object."""
        if not isinstance(
            value, AnnData | DataArray | DataTree | dd.DataFrame | GeoDataFrame
        ):
            return False
        _validate_transform_attrs(value, self._coordinate_system)
        found_type = DataElementType.from_data(value)
        #
        return not (
            found_type is None
            or (
                self.element_type is not None
                and found_type not in self.element_type
            )
            or (element_type is not None and found_type != element_type)
        )

    def _assign_direct_element(
        self,
        value: Any | None,
        element_type: DataElementType | None,
        sampleid: str | None = None,
        key: str | int | None = None,
    ) -> str:
        """Register a direct element and optionally attach sample configs."""
        if element_type is None:
            element_type = DataElementType.from_data(value)
        #
        element_key = self._direct_element_key(element_type, sampleid, key)
        if element_key in self.sdata:
            msg = (
                f"Cannot assign direct element to key {element_key!r} because "
                "it already exists in the data. This  generated key "
                f"{element_key!r} conflicts with an existing key"
                " in the data. To fix this, provide an explicit name or"
                "element_id. "
            )
            raise ValueError(msg)

        self.sdata[element_key] = value

        return element_key

    def _normalize_one_named_config(
        self,
        value: Any | None,
        element_type: DataElementType | None,
        sampleid: str | None,
        key: str | int | None,
        *,
        as_mapping: bool = True,
    ) -> ElementRequest:
        """Normalize mapping-based named configs for samples or elements.

        Always return an ElementRequest, but when ``as_mapping=False``, use the
        value itself as the request name when it is a string or int, rather than
        using the mapping key as the name. This allows for more flexible parsing
        of list/tuple-based configs that do not have explicit names.
        """
        if self.is_direct_element(value, element_type):
            key = str(key) if key is not None else None
            sampleid = str(sampleid) if sampleid is not None else None
            element_id = self._assign_direct_element(
                value, element_type, sampleid, key
            )
            sampleid = sampleid if sampleid is not None else "input"
            return ElementRequest(
                name=key,
                element_id=element_id,
                element_type=DataElementType.from_data(value),
                sampleid=sampleid,
                direct=True,
            )
        #
        return ElementRequest.parse(
            value,
            element_type,
            sampleid,
            key,
            default_element_type=self.element_type,
            as_mapping=as_mapping,
        )

    @staticmethod
    def _parse_configs(
        value: str | Sequence[str] | Mapping[str, Any] | None,
    ) -> tuple[dict[str | int | None, Any], bool]:
        """Parse configs into a mapping of keys to values."""
        if _is_seq(value):
            return dict(enumerate(value)), False
        if isinstance(value, Mapping) and not isinstance(value, DataTree):
            return dict(value), True
        return {None: value}, True

    def normalize(
        self,
        value: str | Sequence[str] | Mapping[str, Any] | None,
        element_type: DataElementType | None = None,
        sampleid: str | None = None,
    ) -> list[ElementRequest]:
        """Normalize sample/element-like input to list of mappings."""
        configs, as_mapping = self._parse_configs(value)
        return [
            self._normalize_one_named_config(
                val, element_type, sampleid, key, as_mapping=as_mapping
            )
            for key, val in configs.items()
        ]

    def _normalize_sample_mappings(
        self, value: Mapping[str, Mapping[str, Any]] | None
    ) -> tuple[dict[str, QueryConfigNormalizer], list[ElementRequest]]:
        """Normalize sample-level config mappings."""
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
                sample_base = QueryConfigNormalizer.from_fields(pconf)
            else:
                elements = pconf
                sample_base = {}
            #
            sample_element = self.normalize(elements, sampleid=sampleid)
            sample_configs[sampleid] = sample_base
            sample_elements.extend(sample_element)
        #
        return sample_configs, sample_elements

    def normalize_samples(
        self, value: str | int | Sequence[str] | Mapping[str, Any] | None
    ) -> tuple[dict[str, QueryConfigNormalizer], list[ElementRequest]]:
        """Normalize sample configs."""
        if value is None:
            return {}, []
        #
        value = [value] if isinstance(value, str | int) else value
        #
        if isinstance(value, Mapping):
            return self._normalize_sample_mappings(value)
        #
        if not _is_seq(value):
            raise TypeError(
                "Sample configs must be a mapping, string, int, list/tuple, or "
                f"None; got {type(value).__name__}."
            )
        #
        if all(isinstance(v, str | int) for v in value):
            return self._normalize_sample_mappings(dict.fromkeys(value, None))
        #
        normalized_elements = self.normalize(value)
        if all(r.sampleid is not None for r in normalized_elements):
            return {}, normalized_elements
        #
        raise ValueError(
            "When sampleids are provided as a list/tuple of "
            "mappings, each entry must have a sampleid specified "
            "in the mapping or as a top-level key; found no "
            "sampleid values in the provided configs."
        )

    def normalize_elements(
        self, value: Mapping[DataElementType, Any] | Mapping[str, Any] | None
    ) -> list[ElementRequest]:
        """Normalize element configs."""
        if value is None:
            return []
        # This is already parsed by the ElementInputParser to a dict
        # of element_type to the input request.
        elements_to_parse = {
            k: v
            for k, v in value.items()
            if (
                v is not None
                and (self.element_type is None or k in self.element_type)
            )
        }
        return [
            r
            for k, val in elements_to_parse.items()
            for r in self.normalize(val, element_type=k)
        ]

    def normalize_inputs(
        self,
        sampleid: (
            str
            | int
            | Sequence[str | int | Mapping[str, Any]]
            | Mapping[str, Any]
            | None
        ),
        element_ids: Mapping[DataElementType, Any],
        **kwargs,
    ) -> ElementRequestSet:
        """Parse raw resolver inputs into ``SpatialData`` and request set."""
        #
        sample_base, sample = self.normalize_samples(sampleid)
        element = self.normalize_elements(element_ids)
        base_config = QueryConfigNormalizer.from_fields(kwargs)
        #
        return ElementRequestSet(sample_base, sample, element, base_config)
