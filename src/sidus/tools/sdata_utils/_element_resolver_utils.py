"""Helper classes for selecting elements from SpatialData instances."""

from collections.abc import Mapping
from typing import Any, Mapping as MappingType, Sequence

from anndata import AnnData
import dask.dataframe as dd
from geopandas import GeoDataFrame
from spatialdata import SpatialData
from spatialdata.models import get_model
from xarray import DataArray, DataTree


from sidus.logging.warnings import _suppress_spatialdata_warnings
from sidus.shared._constants import SpatialDataCONST as SDCONST
from sidus.tools._utils import _is_seq
from sidus.tools.sdata_utils._elements import (
    ALL_ELEMENT_TYPES,
    BaseElement,
    ElementRequest,
    DataElementType,
    ELEMENT_CONFIG_CLASSES,
    SpatialContext,
    TargetConfig,
    TargetConfigNormalizer,
)
from sidus.tools.sdata_utils._utils import (
    lookup_element,
    _validate_transform_attrs,
    get_sidus_keys,
)


def _data_to_element_type(data: Any) -> DataElementType | None:
    """Return the element type for a direct spatial element object."""
    if isinstance(
        data, (AnnData, DataArray, DataTree, dd.DataFrame, GeoDataFrame)
    ):
        return DataElementType(SDCONST.MODEL_TO_ELEMENT_TYPE[get_model(data)])
    return None


class _ElementInputParser:
    """
    Parse :class:`~.ElementHandler` inputs.
    """

    @staticmethod
    def _parse_direct_element_input(
        data,
        element_ids: MappingType[str, Any],
        coordinate_system: str | bool | None,
    ) -> tuple[SpatialData, dict[str, Any]]:
        """Return a SpatialData container and normalized element-id mapping."""

        if not isinstance(
            data, (AnnData, DataArray, DataTree, dd.DataFrame, GeoDataFrame)
        ):
            raise TypeError(
                f"Expected data to be a SpatialData, AnnData, DataArray, "
                f"DataTree, GeoDataFrame, or dask DataFrame; got "
                f"{type(data).__name__}."
            )

        _validate_transform_attrs(data, coordinate_system)
        element_type = _data_to_element_type(data)
        if element_ids[element_type] is not None:
            raise ValueError(
                f"Received data of type {type(data).__name__}, which "
                f"matches element type {element_type!r}, but an "
                f"element id was also provided for that type: "
                f"{element_ids[element_type]!r}."
            )
        element_ids[element_type] = data
        return SpatialData(), element_ids

    def parse_input_data(
        self, data, images, labels, shapes, points, tables, coordinate_system
    ):
        """
        Parse input data and explicit element identifiers into one payload.

        This method handles the various ways that users can specify input data
        to element-resolving accessors

        Accepted element formats include:
            - A SpatialData object containing any combination of elements.
            - A direct element object (for example, an xarray DataArray).
            - Explicit element identifiers provided alongside a SpatialData.
        """
        element_ids = dict(
            zip(
                ALL_ELEMENT_TYPES,
                [images, labels, shapes, points, tables],
            )
        )
        #
        if (
            isinstance(data, SpatialData)
            and coordinate_system is not None
            and coordinate_system is not False
        ):
            with _suppress_spatialdata_warnings():
                data = data.filter_by_coordinate_system(
                    coordinate_system, filter_tables=False
                )

        if data is None:
            data = SpatialData()
        if isinstance(data, SpatialData):
            return data, element_ids
        #
        return self._parse_direct_element_input(
            data, element_ids, coordinate_system
        )


class _ElementRequestNormalizer:
    """
    Normalize sample/element named configs and register direct elements.

    This helper mutates the provided :class:`~spatialdata.SpatialData`
    instance when direct element objects are supplied in named configs.
    """

    def __init__(
        self,
        sdata: SpatialData | None = None,
        element_type: DataElementType | None = None,
        coordinate_system: str | bool | None = None,
    ):
        self.sdata = sdata
        self.element_type = element_type
        self._coordinate_system = coordinate_system
        self._target_config_normalizer = TargetConfigNormalizer()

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
        if isinstance(element_type, DataElementType):
            element_type = element_type.value
        #
        if not key.endswith(f"_{element_type}"):
            key = f"{key}_{element_type}"

        sampleid = sampleid if sampleid is not None else "input"
        key = f"{sampleid}_{key}"

        return key

    def get_element_type(self, value: Any) -> str | None:
        """Return the element type for a direct spatial element object."""

        if value is None or isinstance(value, str):
            return None
        if isinstance(value, AnnData):
            return DataElementType("tables")
        if isinstance(value, (DataArray, DataTree, dd.DataFrame, GeoDataFrame)):
            _validate_transform_attrs(value, self._coordinate_system)
            return _data_to_element_type(value)
        return None

    def is_direct_element(
        self, value: Any, element_type: DataElementType | None = None
    ) -> bool:
        """Return ``True`` when ``value`` is a direct spatial element object."""
        found_type = self.get_element_type(value)
        if found_type is None or (
            self.element_type is not None and found_type != self.element_type
        ):
            return False
        if element_type is not None and found_type != element_type:
            raise ValueError(
                f"Expected direct element of type {element_type!r} but "
                f"got type {found_type!r} for value of type "
                f"{type(value).__name__}."
            )
        return True

    def _assign_direct_element(
        self,
        value: Any | None,
        element_type: DataElementType | None,
        sampleid: str | None = None,
        key: str | int | None = None,
    ) -> str:
        """Register a direct element and optionally attach sample configs."""
        if element_type is None:
            element_type = self.get_element_type(value)
        #
        element_key = self._direct_element_key(element_type, sampleid, key)
        if element_key in self.sdata:
            raise ValueError(f"Element key {element_key!r} already exists.")

        self.sdata[element_key] = value

        return element_key

    def _normalize_one_named_config(
        self,
        value: Any | None,
        element_type: DataElementType | None,
        sampleid: str | None,
        key: str | int | None,
        as_mapping: bool = True,
    ) -> ElementRequest:
        """
        Normalize mapping-based named configs for samples or elements.

        Always return an ElementRequest, but when ``as_mapping=False``, use the
        value itself as the request name when it is a string or int, rather than
        using the mapping key as the name. This allows for more flexible parsing
        of list/tuple-based configs that do not have explicit names.
        """
        key = str(key) if key is not None else None
        sampleid = str(sampleid) if sampleid is not None else None
        if value is None:
            return ElementRequest(
                name=key,
                element_id=key if sampleid is None else None,
                element_type=element_type or self.element_type,
                sampleid=sampleid,
            )
        #
        if self.is_direct_element(value, element_type):
            element_id = self._assign_direct_element(
                value, element_type, sampleid, key
            )
            #
            sampleid = sampleid if sampleid is not None else "input"
            #
            return ElementRequest(
                name=key,
                element_id=element_id,
                element_type=self.get_element_type(value),
                sampleid=sampleid,
                direct=True,
            )
        if isinstance(value, Mapping):
            value = dict(value)
            element_id = value.pop("element_id", key)
            element_type = (
                value.pop("element_type", element_type) or self.element_type
            )
            return ElementRequest(
                name=value.pop("name", key),
                element_id=element_id,
                element_type=element_type,
                sampleid=value.pop("sampleid", sampleid),
                kwargs=self._target_config_normalizer.normalize_fields(value),
            )
        if isinstance(value, (str, int)):
            return ElementRequest(
                name=key if as_mapping else str(value),
                element_id=str(value),
                element_type=element_type or self.element_type,
                sampleid=sampleid,
            )
        if isinstance(element_type, DataElementType):
            element_type = element_type.value
        raise TypeError(
            f"`{element_type}` values must be mappings, str, int, "
            f"direct elements, or None; got {type(value).__name__} "
            f"for key {key!r}."
        )

    def normalize(
        self,
        value: str | Sequence[str] | MappingType[str, Any] | None,
        element_type: DataElementType | None = None,
        sampleid: str | None = None,
    ) -> list[ElementRequest]:
        """
        Normalize sample/element-like input to list of mappings.
        """
        if isinstance(value, Mapping) and not isinstance(value, DataTree):
            out = []
            for key, val in value.items():
                out.append(
                    self._normalize_one_named_config(
                        val, element_type, sampleid, key
                    )
                )
            return out

        if _is_seq(value):
            out = []
            for key, val in enumerate(value):
                out.append(
                    self._normalize_one_named_config(
                        val, element_type, sampleid, key, False
                    )
                )
            return out
        return [
            self._normalize_one_named_config(
                value, element_type, sampleid, None
            )
        ]

    def _normalize_one_sample_mapping(
        self, sampleid: str | None, config: MappingType[str, Any] | None
    ) -> tuple[dict[str, Any], list[ElementRequest]]:
        """Normalize one sample-level config mapping."""
        config = {} if config is None else config
        #
        if isinstance(config, Mapping) and not isinstance(config, DataTree):
            config = dict(config)
            elements = config.pop("elements", None)
            sample_base = self._target_config_normalizer.normalize_fields(
                config
            )
        else:
            elements = config
            sample_base = {}
        #
        sample_elements = self.normalize(elements, sampleid=sampleid)
        #
        return sample_base, sample_elements

    def _normalize_sample_mappings(
        self, value: MappingType[str, MappingType[str, Any]] | None
    ) -> tuple[dict[str, dict[str, Any]], list[ElementRequest]]:
        """Normalize sample-level config mappings."""
        #
        sample_configs = {}
        sample_elements = []
        #
        for sampleid, config in value.items():
            sample_base, sample_element = self._normalize_one_sample_mapping(
                sampleid, config
            )
            sample_configs[sampleid] = sample_base
            sample_elements.extend(sample_element)
        #
        return sample_configs, sample_elements

    def normalize_samples(
        self, value: str | int | Sequence[str] | MappingType[str, Any] | None
    ) -> tuple[dict[str, Any], list[ElementRequest]]:
        """Normalize sample configs."""
        if value is None:
            return {}, []
        #
        if isinstance(value, Mapping):
            return self._normalize_sample_mappings(value)
        #
        value = [value] if isinstance(value, (str, int)) else value
        #
        if not _is_seq(value):
            raise TypeError(
                "Sample configs must be a mapping, string, int, list/tuple, or "
                f"None; got {type(value).__name__}."
            )
        if all(isinstance(v, (str, int)) for v in value):
            return self._normalize_sample_mappings({s: None for s in value})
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
        self, value: MappingType[str, Any] | None
    ) -> list[ElementRequest]:
        """Normalize element configs."""
        if value is None:
            return []
        # This is already parsed by the ElementInputParser to a dict
        # of element_type to the input request.
        value = dict(value)
        element_configs: list[ElementRequest] = []
        for element_type, element in value.items():
            if (
                self.element_type is not None
                and element_type != self.element_type
            ):
                continue
            if element is not None:
                element_configs.extend(self.normalize(element, element_type))
        #
        return element_configs


class _ElementConfigResolver:
    """Resolve sample-level and element-level selection configs."""

    def __init__(self, element_type: DataElementType | None = None):
        self.element_type = element_type

    @staticmethod
    def _request_key(
        request: ElementRequest,
    ) -> tuple[str | None, DataElementType | None]:
        """Return the per-type identity for a request."""
        return request.name, request.element_type

    @staticmethod
    def _element_types_match(
        element_request: ElementRequest,
        sample_request: ElementRequest,
    ) -> bool:
        """Return True when requests can be merged by element type."""
        element_type = element_request.element_type
        sample_type = sample_request.element_type
        return (
            element_type is None
            or sample_type is None
            or element_type == sample_type
        )

    @staticmethod
    def merge_requests(
        name: str,
        sampleid: str | None,
        element_request: ElementRequest | None = None,
        sample_request: ElementRequest | None = None,
    ) -> ElementRequest:
        """
        Combine element and sample-level element requests.

        Prioritize sample-level request values over global request values, but
        validate that sampleid values are consistent with the current sampleid
        context.
        """
        if element_request is None and sample_request is None:
            raise RuntimeError("Expected at least one request.")

        base = element_request or ElementRequest(name=name)
        override = sample_request or ElementRequest(name=name)

        return base.merge(override, name=name, sampleid=sampleid)

    def _validate_output_element_type_requests(
        self, sampleid, out, sample_defaults: ElementRequest | None
    ) -> list:
        #
        for element_type in ALL_ELEMENT_TYPES:
            #
            if (
                self.element_type is not None
                and element_type != self.element_type
            ):
                continue
            #
            if not any(
                config[2].element_type == element_type for config in out
            ):

                merged = ElementRequest(
                    element_type=element_type, sampleid=sampleid
                )
                if sample_defaults is not None:
                    merged = sample_defaults.merge(merged)
                #
                out.append((None, sample_defaults, merged))
        #
        return out

    def requests_for_sample(
        self,
        sampleid: str | None,
        element_requests: list[ElementRequest],
        sample_requests: list[ElementRequest],
    ) -> list[
        tuple[ElementRequest | None, ElementRequest | None, ElementRequest]
    ]:
        """
        Build merged request candidates for one sample.

        Returns tuples of
        ``(element_request, sample_request, merged_request)``.
        """
        #
        sample_named = [
            s
            for s in sample_requests
            if s.name is not None or s.element_id is not None
        ]
        #
        out = []
        used_element_keys = set()

        # 1) Match sample-element requests with element requests by
        # `name`` first, then by `element id`.
        for sample_request in sample_named:
            element_request = [
                config
                for config in element_requests
                if config.name == sample_request.name
                and self._element_types_match(config, sample_request)
            ]
            if len(element_request) == 0:
                element_request = [
                    config
                    for config in element_requests
                    if config.element_id == sample_request.element_id
                    and self._element_types_match(config, sample_request)
                ]
            if len(element_request) > 1:
                raise ValueError(
                    f"Multiple global element requests match sample request "
                    f"{sample_request} for sample {sampleid!r}; unable to "
                    f"resolve which to merge with found {element_request} "
                )
            element_request = next(iter(element_request), None)
            merged = self.merge_requests(
                sample_request.name, sampleid, element_request, sample_request
            )
            out.append((element_request, sample_request, merged))
            #
            if element_request is not None:
                used_element_keys.add(self._request_key(element_request))
        # 2) Replicate unmatched element requests across this sample
        # scope, applying sample-default scope overrides when present.
        # E.g. a request for "image" would be applied to each sample,
        # but request for "sample1_image" would only be applied to
        # "sample1".
        sample_defaults = [
            s
            for s in sample_requests
            if s.name is None and s.element_id is None
        ]
        if len(sample_defaults) > 1:
            raise ValueError(
                f"Multiple sample-level default requests found for sample "
                f"{sampleid!r}; unable to resolve which to apply to unmatched "
                f"element requests. Found: {sample_defaults}"
            )
        sample_defaults = (
            sample_defaults[0] if len(sample_defaults) > 0 else None
        )
        #
        for element_request in element_requests:
            if self._request_key(element_request) in used_element_keys:
                continue
            merged = element_request.merge(sample_defaults, sampleid=sampleid)
            out.append((element_request, sample_defaults, merged))
            used_element_keys.add(self._request_key(element_request))
        return self._validate_output_element_type_requests(
            sampleid, out, sample_defaults
        )


class _ElementSelector:
    """Lookup concrete element keys from resolved selection configs."""

    _DEFAULT_SAMPLE_LABELS = {
        DataElementType.IMAGES: "image",
        DataElementType.LABELS: "labels",
        DataElementType.SHAPES: None,
        DataElementType.POINTS: None,
        DataElementType.TABLES: None,
    }

    def __init__(
        self,
        sdata: SpatialData,
        element_type: DataElementType | None,
        strict: bool = False,
    ):
        self.sdata = sdata
        self.element_type = element_type
        self.strict = strict

    def valid_element_keys(self, element_type: DataElementType) -> list[str]:
        """
        Return available element keys for one ``SpatialData`` element type.
        """
        possible_elements = getattr(self.sdata, element_type)
        if possible_elements:
            return possible_elements
        if self.element_type == element_type:
            if isinstance(element_type, DataElementType):
                element_type = element_type.value
            raise ValueError(f"No {element_type} elements found in the data.")
        return []

    def safe_lookup_element(
        self,
        element_type: DataElementType | None,
        element_id: str | None,
        sampleid: str | None,
    ) -> list[str]:
        """Lookup matching element keys using fallback label rules."""
        if element_type is None:
            out = []
            for et in ALL_ELEMENT_TYPES:
                out.extend(self.safe_lookup_element(et, element_id, sampleid))
            return out
        #
        if self.element_type is not None and element_type != self.element_type:
            return []
        #
        keys = self.valid_element_keys(element_type)
        fallback_label = self._DEFAULT_SAMPLE_LABELS[element_type]

        if element_id is not None:
            return lookup_element(
                keys, element_id, sampleid=sampleid, exclusive_label=True
            )
        if sampleid is not None:
            return lookup_element(keys, fallback_label, sampleid=sampleid)
        if fallback_label is not None:
            return lookup_element(keys, fallback_label)
        if not self.strict:
            return list(keys)
        return []


class _ElementParser:
    """
    Parse concrete element keys from resolved selections to typed configs.
    """

    def __init__(
        self,
        sdata: SpatialData,
        column: str | MappingType[str, Any] | list | None = None,
        groups: str | MappingType[str, Any] | list | None = None,
        context: SpatialContext | None = None,
        base_config: dict[str, Any] | None = None,
        samples_config: dict[str, Any] | None = None,
    ):
        self.sdata = sdata
        self.context = context or SpatialContext(bbox=None)
        #
        self._target_normalizer = TargetConfigNormalizer()
        self._in_base_config = dict(base_config or {})
        self._in_annotation = self._target_normalizer.annotation(
            column=column, groups=groups
        )
        #
        self._samples_config = dict(samples_config or {})

    def _base_config(self, element_type: DataElementType) -> dict[str, Any]:
        """Return the base config for an element type."""
        if element_type == DataElementType.TABLES:
            return self._in_base_config
        return {
            **self._in_base_config,
            **{
                "bbox": self.context.bbox,
                "coordinate_system": self.context.coordinate_system,
            },
        }

    def _annotation(self, element_type: DataElementType) -> dict[str, Any]:
        """Return the annotation config for an element type."""
        if element_type == DataElementType.TABLES:
            return self._in_annotation
        return {}

    def merge_configs(
        self,
        sampleid: str | None,
        element_type: DataElementType,
        element_request: ElementRequest | None,
        sample_request: ElementRequest | None,
    ) -> dict[str, Any]:
        """
        Merge multiple sample/element configs with precedence for later configs.
        """
        out = {}
        element_kwargs = element_request.kwargs if element_request else None
        sample_configs = self._samples_config.get(sampleid, {})
        sample_kwargs = sample_request.kwargs if sample_request else None

        configs = [
            self._base_config(element_type),
            self._annotation(element_type),
            element_kwargs,
            sample_configs,
            sample_kwargs,
        ]
        for config in configs:
            if not config:
                continue
            for key, value in config.items():
                if value is not None:
                    out[key] = value
        return out

    def parse_resolved_requests(
        self,
        element_id: str,
        sampleid: str | None,
        request: ElementRequest,
        element_request: ElementRequest | None = None,
        sample_request: ElementRequest | None = None,
    ) -> BaseElement | None:
        """
        Parse resolved element requests to typed element configs.

        This is used to convert resolved element requests to typed configs that
        can be used for downstream processing and error messages.
        """
        element = self.sdata[element_id]
        element_type = _data_to_element_type(element)
        #
        config = self.merge_configs(
            sampleid, element_type, element_request, sample_request
        )
        #
        if not request.direct and element_type == DataElementType.TABLES:
            #
            if config.get("column", {}) or config.get("groups", {}):
                config = self._target_normalizer.get_table_target_fields(
                    element_id, element, config
                )
                if not (config.get("column", {}) or config.get("groups", {})):
                    return None
            dtype = config.get("dtype", None)
            if dtype is not None and get_sidus_keys(element)[0] != dtype:
                return None
        #
        return self.to_typed_element(
            element_id, element_type, request, **config
        )

    def to_typed_element(
        self,
        element_id: str,
        element_type: DataElementType,
        request: ElementRequest,
        **kwargs,
    ) -> BaseElement:
        """
        Convert resolved element requests to typed element.
        """
        print(kwargs)
        element_cls: BaseElement = ELEMENT_CONFIG_CLASSES.get(element_type)
        if element_cls is None:
            if isinstance(element_type, DataElementType):
                element_type = element_type.value
            raise ValueError(f"Unsupported element type: {element_type!r}.")

        element = element_cls.from_request(
            element_id, element_type, request, **kwargs
        )
        #
        return element


def _validate_table_name_consistency(
    target_kwargs: dict[str, TargetConfig],
) -> str | None:
    """
    Validate that all requested targets point to a single table name.

    Returns:
        Resolved table name if provided by any target config, else ``None``.

    Raises:
        ValueError: If requested targets reference multiple table names.
    """
    table_names = {
        t.table_name for t in target_kwargs.values() if t.table_name is not None
    }

    if len(table_names) > 1:
        raise ValueError(
            f"All requested columns must resolve against the same table, "
            f"got multiple table names: {table_names} "
            f"for columns {list(target_kwargs.keys())}."
        )
    return next(iter(table_names), None)
