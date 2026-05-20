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
from sidus.tools.elements._elements import (
    ALL_ELEMENT_TYPES,
    BaseElement,
    ElementRequest,
    ElementRequestSet,
    DataElementType,
    ELEMENT_CONFIG_CLASSES,
    SpatialContext,
    TargetConfig,
)
from sidus.tools.sdata_utils import (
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


class TargetConfigNormalizer:
    """
    Normalize column/group-style target configurations.

    Normalized structure::

        {
            f"{name}_{i}": {
                target_name: target_kwargs
            }
        }

    Examples:
        >>> n = TargetConfigNormalizer()
        >>> n.normalize("phenotype", name="groups")
        {"groups_0": {"phenotype": {"vals": None}}}

        >>> n.normalize({"phenotype": ["CD8", "Treg"]}, name="groups")
        {"groups_0": {"phenotype": {"vals": ["CD8", "Treg"]}}}
    """

    def __init__(self, *, allow_list: bool = True):
        self.allow_list = allow_list

    @staticmethod
    def drop_empty_values(config: MappingType[str, Any]) -> dict[str, Any]:
        """Drop keys whose values are ``None`` or empty container values."""
        return {
            key: value
            for key, value in config.items()
            if value not in (None, {}, [])
        }

    def normalize_one(
        self, value: str | MappingType[str, Any], name: str
    ) -> dict[str, dict[str, Any]]:
        """
        Normalize one target specification entry.

        Examples:
            >>> n = TargetConfigNormalizer()
            >>> n.normalize_one("phenotype", name="groups")
            {"phenotype": TargetConfig(vals=None, vals_key="phenotype")}
        """
        if isinstance(value, str):
            out = {value: TargetConfig(key=value)}

        elif isinstance(value, Mapping):
            out = {}
            for key, config in value.items():
                if isinstance(config, TargetConfig):
                    out[str(key)] = config
                elif isinstance(config, Mapping):
                    out[str(key)] = TargetConfig(key=str(key), **config)
                else:
                    out[str(key)] = TargetConfig(key=str(key), vals=config)
        else:
            raise TypeError(
                f"`{name}` entries must be strings or mappings; "
                f"got {type(value).__name__}."
            )

        return out

    def normalize(
        self,
        value: (
            str
            | MappingType[str, Any]
            | Sequence[str | MappingType[str, Any]]
            | None
        ),
        name: str,
        allow_list: bool | None = None,
    ) -> dict[str, dict[str, dict[str, Any]]]:
        """
        Normalize column/group-like input to numbered target configs.

        Returned structure::

            {f"{name}_{i}": {target_name: target_kwargs}}

        Use this for arguments such as ``column`` and ``groups``.

        Examples:
            >>> n = TargetConfigNormalizer(allow_list=True)
            >>> n.normalize("phenotype", name="groups")
            {"groups_0": {"phenotype": TargetConfig(key="phenotype")}}

            >>> n.normalize({"phenotype": ["CD8", "Treg"]}, name="groups")
            {
                "groups_0": {
                    "phenotype": TargetConfig(
                        key="phenotype", vals=["CD8", "Treg"]
                    )
                }
            }

            >>> n.normalize(
            ...     [
            ...         "phenotype",
            ...         {"response": None},
            ...         {"immune": True, "phenotype": "CD8"},
            ...     ],
            ...     name="groups",
            ... )
            {
                "groups_0": {
                    "phenotype": TargetConfig(key="phenotype")
                },
                "groups_1": {
                    "response": TargetConfig(key="response")
                },
                "groups_2": {
                    "immune": TargetConfig(key="immune", vals=True),
                    "phenotype": TargetConfig(key="phenotype", vals="CD8"),
                },
            }
        """
        allow_list = self.allow_list if allow_list is None else allow_list
        #
        if value is None:
            return {}
        if isinstance(value, (str, Mapping)):
            items = [value]
        elif _is_seq(value):
            if not allow_list:
                raise TypeError(f"`{name}` does not accept list/tuple input.")
            items = value
        else:
            raise TypeError(
                f"`{name}` must be None, a string, mapping, or list/tuple; "
                f"got {type(value).__name__}."
            )
        #
        out = {}
        #
        for i, item in enumerate(items):
            if not isinstance(item, (str, Mapping)):
                raise TypeError(
                    f"`{name}` entries must be strings or mappings; "
                    f"got {type(item).__name__}."
                )

            out[f"{name}_{i}"] = self.normalize_one(item, name=name)
        #
        return out

    def normalize_fields(
        self,
        config: MappingType[str, Any],
        *,
        fields: Sequence[str] = ("column", "groups"),
    ) -> dict[str, Any]:
        """
        Normalize target fields inside a broader sample/element config.

        Normalizes by looking for the specified ``fields`` in the
        provided ``config`` and normalizes the values to numbered target
        configs using :meth:`normalize`.

        Examples:
            >>> n = TargetConfigNormalizer()
            >>> n.normalize_fields(
            ...     {"column": "phenotype", "table": "cell_table"}
            ... )
            {
                "column": {
                    "column_0": {
                        "phenotype": TargetConfig(key="phenotype")
                    }
                },
                "table": "cell_table",
            }
        """
        config = dict(config)

        for fld in fields:
            if fld in config:
                config[fld] = self.normalize(config[fld], name=fld)

        return config

    def annotation(
        self,
        *,
        column=None,
        groups=None,
    ) -> dict[str, Any]:
        """
        Build a base normalized config used during target-resolution merges.
        """
        config = {
            "column": self.normalize(column, name="column"),
            "groups": self.normalize(groups, name="groups"),
        }

        return self.drop_empty_values(config)

    def flatten(
        self, config: MappingType[str, Any], name: str
    ) -> dict[str, Any]:
        """
        Flatten normalized target configs back to original input format.

        This is used when propagating resolved configs back to users in error
        messages and other outputs.

        Args:
            config: Normalized config to flatten and remove top level numbered
                keys to a key - :class:`~.TargetConfig` mapping.

        Returns:
            Flattened config with numbered keys removed.
        """
        out = {}
        for numbered_key, targets in config.items():
            if not numbered_key.startswith(f"{name}_"):
                continue
            for target_key, target_config in targets.items():
                if not isinstance(target_config, TargetConfig):
                    raise TypeError(
                        f"Expected TargetConfig in config values but got "
                        f"{type(target_config).__name__} for key "
                        f"{target_key!r} in {numbered_key!r}."
                    )
                out[target_key] = target_config
        return out

    def get_table_target_configs(
        self,
        element_id: str,
        table: AnnData,
        target_configs: MappingType[str, MappingType[str, TargetConfig]],
        name: str,
    ) -> dict[str, TargetConfig]:
        """
        Resolve where keys come from in ``table`` and return the configs.

        Args:
            element_id: Element key used for error messages.
            table: Table to check for target keys.
            target_configs: Normalized target configs to check against
                ``table``.
            name: Top-level target field name for error messages.

        Returns:
            Subset of ``target_configs`` that can be resolved against ``table``
            with top-level numbered keys removed.
        """
        table_config_matches = {}
        for numbered_key, numbered_config in target_configs.items():
            #
            table_targets = {}
            for target_key, target_config in numbered_config.items():
                #
                data_key = target_config.get_table_target_keys(
                    element_id, table
                )
                if data_key is not None:
                    table_targets[target_key] = target_config
                #
            if len(table_targets) == len(numbered_config):
                table_config_matches[numbered_key] = table_targets
        #
        return self.flatten(table_config_matches, name=name)

    def get_table_target_fields(
        self,
        element_id: str,
        table: AnnData,
        target_configs: MappingType[str, MappingType[str, TargetConfig]],
        *,
        fields: Sequence[str] = ("column", "groups"),
    ) -> dict[str, dict[str, TargetConfig]]:
        """
        Extract target fields that can be resolved in ``table``.

        This is used to provide more specific error messages when requested
        targets cannot be found in a resolved table.
        """
        target_configs = dict(target_configs)

        for fld in fields:
            if fld in target_configs:
                target_configs[fld] = self.get_table_target_configs(
                    element_id, table, target_configs[fld], fld
                )

        return target_configs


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
            zip(ALL_ELEMENT_TYPES, [images, labels, shapes, points, tables])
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


ElementIdInputs = Mapping[DataElementType, Any]
ResolvedCandidate = tuple[
    ElementRequest | None, ElementRequest | None, ElementRequest
]


class ElementRequestNormalizer:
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
        self, value: ElementIdInputs | MappingType[str, Any] | None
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

    def normalize_requests(
        self,
        *,
        sampleid: str | int | Sequence[str] | MappingType[str, Any] | None,
        element_ids: ElementIdInputs,
        base_config: MappingType[str, Any] | None = None,
    ) -> ElementRequestSet:
        """
        Normalize parsed sample and element selector inputs to a request set.
        """
        sample_base, sample_requests = self.normalize_samples(sampleid)
        element_requests = self.normalize_elements(element_ids)
        return ElementRequestSet(
            sample_base=sample_base,
            sample_requests=sample_requests,
            element_requests=element_requests,
            base_config=dict(base_config or {}),
        )

    def normalize_inputs(
        self,
        *,
        data,
        sampleid: str | int | Sequence[str] | MappingType[str, Any] | None,
        images_element_id=None,
        labels_element_id=None,
        shapes_element_id=None,
        points_element_id=None,
        table_name=None,
        element_type: DataElementType | None = None,
        coordinate_system: str | bool | None = None,
        base_config: MappingType[str, Any] | None = None,
    ) -> tuple[SpatialData, ElementRequestSet]:
        """Parse raw resolver inputs into ``SpatialData`` and request set."""
        sdata, element_ids = _ElementInputParser().parse_input_data(
            data,
            images_element_id,
            labels_element_id,
            shapes_element_id,
            points_element_id,
            table_name,
            coordinate_system,
        )
        self.sdata = sdata
        self.element_type = element_type
        self._coordinate_system = coordinate_system
        request_set = self.normalize_requests(
            sampleid=sampleid, element_ids=element_ids, base_config=base_config
        )
        return sdata, request_set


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
        base_config = dict(base_config or {})
        column = (
            column if column is not None else base_config.pop("column", None)
        )
        groups = (
            groups if groups is not None else base_config.pop("groups", None)
        )
        self._in_base_config = base_config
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
