"""Helper classes for selecting elements from SpatialData instances."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Optional, Any, Self

from anndata import AnnData
import dask.dataframe as dd
from geopandas import GeoDataFrame
from spatialdata import SpatialData
from spatialdata.models import get_model
from xarray import DataArray, DataTree


from sidus.logging.warnings import _suppress_spatialdata_warnings
from sidus.shared._constants import SpatialDataCONST as SDCONST
from sidus.tools._utils import _is_seq
from sidus.tools.sdata_utils._utils import (
    lookup_element,
    _validate_transform_attrs,
    _get_table_value_key,
)


@dataclass
class TargetSpec:
    """
    Represent one normalized target-selection specification.

    The outer mapping key corresponds to the requested table key (for example
    a column/group key). This object stores how that key should be resolved,
    including optional table context and lookup modifiers.
    """

    key: str
    vals: Any = None
    layer: str | None = None
    var_column: str | None = None
    table_name: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_value(
        cls,
        key: str,
        value: Any,
        *,
        vals_key: str = "vals",
    ) -> Self:
        """
        Build :class:`~.TargetSpec` from scalar, sequence, mapping, or ``None``

        Args:
            key: Canonical target key to resolve.
            value: Input value describing target filtering behavior.
            vals_key: Mapping key name that stores explicit target values.

        Returns:
            Normalized :class:`~.TargetSpec` instance.

        Raises:
            ValueError: If both ``vals_key`` and ``key`` aliases are provided
                with conflicting values.
        """
        if isinstance(value, cls):
            if value.key == key:
                return value
            raise ValueError(
                f"Received {cls.__name__} with key {value.key!r} but expected "
                f"key {key!r}."
            )

        if value is None:
            return cls(key=key, vals=None)

        if isinstance(value, Mapping):
            value = dict(value)
            #
            has_vals_key = vals_key in value
            has_key_alias = key in value
            #
            if has_vals_key and has_key_alias:
                if value[vals_key] != value[key]:
                    raise ValueError(
                        f"Target spec for {key!r} received both "
                        f"{vals_key!r} and key alias {key!r} with different "
                        "values."
                    )

                vals = value.pop(vals_key)
                value.pop(key)
            elif has_vals_key:
                vals = value.pop(vals_key)
            elif has_key_alias:
                vals = value.pop(key)
            else:
                vals = None
            #
            known = {
                "vals": vals,
                "layer": value.pop("layer", None),
                "var_column": value.pop("var_column", None),
                "table_name": value.pop("table_name", None),
            }

            return cls(key=key, **known, extra=value)

        if _is_seq(value):
            return cls(key=key, vals=list(value))

        return cls(key=key, vals=value)

    def to_dict(self, *, vals_key: str = "vals") -> dict[str, Any]:
        """
        Convert this spec to a plain dictionary representation.
        """
        out = {
            "key": self.key,
            vals_key: self.vals,
            "layer": self.layer,
            "var_column": self.var_column,
            "table_name": self.table_name,
        }

        out = {k: v for k, v in out.items() if v is not None}
        out.update(self.extra)
        return out

    def __str__(self) -> str:
        o = "TargetSpec:\n"
        for fld, value in self.to_dict().items():
            if value is not None:
                o += f"\t{fld}={value!r},\n"
        return o

    def get_data_key(self, table, strict: bool = False) -> Optional[str]:
        """
        Resolve the likely data key in ``table`` represented by this spec.
        """
        return _get_table_value_key(table, self.key, self.var_column, strict)


class TargetSpecNormalizer:
    """
    Normalize column/group-style target specifications.

    Normalized structure::

        {
            f"{name}_{i}": {
                target_name: target_kwargs
            }
        }

    Examples:
        >>> n = TargetSpecNormalizer()
        >>> n.normalize("phenotype", name="groups")
        {"groups_0": {"phenotype": {"vals": None}}}

        >>> n.normalize({"phenotype": ["CD8", "Treg"]}, name="groups")
        {"groups_0": {"phenotype": {"vals": ["CD8", "Treg"]}}}
    """

    def __init__(self, *, allow_list: bool = False):
        self.allow_list = allow_list

    @staticmethod
    def _drop_empty_values(spec: Mapping[str, Any]) -> dict[str, Any]:
        """Drop keys whose values are ``None`` or empty container values."""
        return {
            key: value
            for key, value in spec.items()
            if value not in (None, {}, [])
        }

    def normalize_one(
        self, value: str | Mapping[str, Any], name: str
    ) -> dict[str, dict[str, Any]]:
        """
        Normalize one target specification entry.

        Examples:
            >>> n = TargetSpecNormalizer()
            >>> n.normalize_one("phenotype", name="groups")
            {"phenotype": TargetSpec(vals=None, vals_key="phenotype")}

            >>> n.normalize_one({"phenotype": ["CD8", "Treg"]})
            {
                "phenotype": TargetSpec(
                    vals=["CD8", "Treg"], vals_key="phenotype"
                )
            }

            >>> n.normalize_one({
            ...    "immune": {
            ...        "var_column": "phenotype", "vals": ["CD8", "Treg"],
            ...    }
            ... })
            {
                "immune": TargetSpec(
                    var_column="phenotype",
                    vals=["CD8", "Treg"],
                    vals_key="immune",
                )
            }
        """
        if isinstance(value, str):
            out = {value: TargetSpec.from_value(value, None)}

        elif isinstance(value, Mapping):
            out = {
                str(key): TargetSpec.from_value(
                    str(key),
                    spec,
                )
                for key, spec in value.items()
            }
        else:
            raise TypeError(
                f"`{name}` entries must be strings or mappings; "
                f"got {type(value).__name__}."
            )

        return out

    def normalize(
        self,
        value: (
            str | Mapping[str, Any] | Sequence[str | Mapping[str, Any]] | None
        ),
        name: str,
        allow_list: bool | None = None,
    ) -> dict[str, dict[str, dict[str, Any]]]:
        """
        Normalize column/group-like input to numbered target specs.

        Returned structure::

            {f"{name}_{i}": {target_name: target_kwargs}}

        Use this for arguments such as ``column`` and ``groups``.

        Examples:
            >>> n = TargetSpecNormalizer(allow_list=True)
            >>> n.normalize("phenotype", name="groups")
            {"groups_0": {"phenotype": TargetSpec(key="phenotype")}}

            >>> n.normalize({"phenotype": ["CD8", "Treg"]}, name="groups")
            {
                "groups_0": {
                    "phenotype": TargetSpec(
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
                    "phenotype": TargetSpec(key="phenotype")
                },
                "groups_1": {
                    "response": TargetSpec(key="response")
                },
                "groups_2": {
                    "immune": TargetSpec(key="immune", vals=True),
                    "phenotype": TargetSpec(key="phenotype", vals="CD8"),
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
        spec: Mapping[str, Any],
        *,
        fields: Sequence[str] = ("column", "groups"),
    ) -> dict[str, Any]:
        """
        Normalize target fields inside a broader sample/element spec.

        Examples:
            >>> n = TargetSpecNormalizer()
            >>> n.normalize_fields(
            ...     {"column": "phenotype", "table": "cell_table"}
            ... )
            {
                "column": {
                    "column_0": {
                        "phenotype": TargetSpec(key="phenotype")
                    }
                },
                "table": "cell_table",
            }
        """
        spec = dict(spec)

        for fld in fields:
            if fld in spec:
                spec[fld] = self.normalize(spec[fld], name=fld)

        return spec

    def target_attr(
        self, spec: Any, attr="names", reduce: bool = False
    ) -> list[str]:
        """
        Extract attributes from normalized target specifications.

        In nested group expressions, the inner key (for example
        ``"phenotype"``) is treated as the table column.

        Args:
            spec: Normalized target specification mapping.
            attr: Attribute name to extract from nested
                :class:`~.TargetSpec` objects.
                Use ``"names"`` to return outer target names.
            reduce: If ``True``, return unique values preserving order.

        Returns:
            Extracted values, reduced if requested, or ``None`` when empty.

        Examples:
            >>> n = TargetSpecNormalizer()
            >>> spec = n.normalize(
            ...     {"phenotype": ["CD8", "Treg"]}, name="groups"
            ... )
            >>> n.target_attr(spec, attr="names")
            ["phenotype"]

            >>> n.target_attr(spec, attr="vals")
            ["CD8", "Treg"]

            >>> n.target_attr(spec, attr="vals", reduce=True)
            ["CD8", "Treg"]
        """
        out = []
        for numbered_spec in spec.values():
            if attr == "names":
                out.extend(str(key) for key in numbered_spec)
            else:
                vals = []
                for target_spec in numbered_spec.values():
                    if isinstance(target_spec, TargetSpec):
                        vals.append(getattr(target_spec, attr, None))
                out.extend(v for v in vals)
        #
        if len(out) == 0:
            return None
        out = out[0] if len(out) == 1 and isinstance(out[0], list) else out
        #
        if reduce:
            return list(dict.fromkeys(out))
        return out

    def _check_spec_keys(self, spec: Mapping[str, Any], table) -> bool:
        """
        Check whether keys in a target spec can be resolved in ``table``.
        """
        for numbered_spec in spec.values():
            if not isinstance(numbered_spec, Mapping):
                continue
            for target_spec in numbered_spec.values():
                if isinstance(target_spec, TargetSpec):
                    data_key = target_spec.get_data_key(table)
                    if data_key is None:
                        return False
        return True

    def table_has_target_keys(self, table, column, groups) -> bool:
        """
        Validate table compatibility with normalized ``column``/``groups``.
        """
        column = column or {}
        groups = groups or {}

        if len(column) == 0 and len(groups) == 0:
            return True

        if len(column) > 0 and not self._check_spec_keys(column, table):
            return False

        if len(groups) > 0 and not self._check_spec_keys(groups, table):
            return False

        return True

    def base_spec(
        self,
        *,
        column=None,
        groups=None,
        **kwargs,
    ) -> dict[str, Any]:
        """Build a base normalized spec used during target-resolution merges."""
        spec = {
            "column": self.normalize(column, name="column"),
            "groups": self.normalize(groups, name="groups"),
            **kwargs,
        }

        return self._drop_empty_values(spec)

    def flatten(self, spec: Mapping[str, Any], name: str) -> dict[str, Any]:
        """
        Flatten normalized target specs back to original input format.

        This is used when propagating resolved specs back to users in error
        messages and other outputs.

        Args:
            spec: Normalized spec to flatten and remove top level numbered
                keys to a key - :class:`~.TargetSpec` mapping.

        Returns:
            Flattened spec with numbered keys removed.
        """
        out = {}
        for numbered_key, targets in spec.items():
            if not numbered_key.startswith(f"{name}_"):
                continue
            for target_key, target_spec in targets.items():
                if not isinstance(target_spec, TargetSpec):
                    raise TypeError(
                        f"Expected TargetSpec in spec values but got "
                        f"{type(target_spec).__name__} for key "
                        f"{target_key!r} in {numbered_key!r}."
                    )
                out[target_key] = target_spec
        return out

    def flatten_fields(
        self,
        spec: Mapping[str, Any],
        *,
        fields: Sequence[str] = ("column", "groups"),
    ) -> dict[str, Any]:
        """
        Flatten target fields inside a broader sample/element spec.

        Examples:
            >>> n = TargetSpecNormalizer()
            >>> n.flatten_fields(
            ...     {
            ...         "column": {
            ...             "column_0": {
            ...                 "phenotype": TargetSpec(key="phenotype")
            ...             },
            ...         "table": "cell_table",
            ...     },
            ... )
            {"column": "phenotype", "table": "cell_table"}

        """
        spec = dict(spec)

        for fld in fields:
            if fld in spec:
                spec[fld] = self.flatten(spec[fld], name=fld)

        return spec


class _ElementInputParser:
    """
    Parse :class:`~.ElementHandler` inputs.
    """

    @staticmethod
    def _parse_direct_element_input(
        data,
        element_ids: Mapping[str, Any],
        coordinate_system: Optional[str | bool],
    ) -> tuple[SpatialData, dict[str, Any]]:
        """Return a SpatialData container and normalized element-id mapping."""

        _validate_transform_attrs(data, coordinate_system)
        model = get_model(data)

        for model_type, element_type in SDCONST.MODEL_TO_ELEMENT_TYPE.items():
            if model == model_type:
                if element_ids[element_type] is not None:
                    raise ValueError(
                        f"Received data of type {type(data).__name__}, which "
                        f"matches element type {element_type!r}, but an "
                        f"element id was also provided for that type: "
                        f"{element_ids[element_type]!r}."
                    )
                element_ids[element_type] = data
                return SpatialData(), element_ids

        supported = ", ".join(SDCONST.MODEL_TO_ELEMENT_TYPE.values())
        raise TypeError(
            "`data` must be a SpatialData object or compatible SpatialData "
            f"element. Supported element types are: {supported}. "
            f"Got {type(data).__name__}."
        )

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
                list(SDCONST.MODEL_TO_ELEMENT_TYPE.values()),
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


class _NamedSpecNormalizer:
    """
    Normalize sample/element named specs and register direct elements.

    This helper mutates the provided :class:`~spatialdata.SpatialData`
    instance when direct element objects are supplied in named specs.
    """

    def __init__(
        self,
        sdata: SpatialData | None = None,
        coordinate_system: str | bool | None = None,
    ):
        self.sdata = sdata
        self._coordinate_system = coordinate_system

    @staticmethod
    def _direct_element_key(
        _id: str, key: Any, sampleid: str | None, register: bool = False
    ) -> str:
        """Build a stable key for a direct element assignment."""
        key = str(key)

        if not key.startswith(f"{_id}_"):
            key = f"{_id}_{key}"

        if not register or sampleid is not None:
            key = f"{sampleid}_{key}"

        return key

    @staticmethod
    def is_direct_element(
        element_type: str, value: Any, coordinate_system: Optional[str | bool]
    ) -> bool:
        """Return ``True`` when ``value`` is a direct spatial element object."""

        if value is None or isinstance(value, str) or element_type == "samples":
            return False
        if element_type == "tables":
            return isinstance(value, AnnData)
        if element_type == "shapes" and isinstance(value, GeoDataFrame):
            _validate_transform_attrs(value, coordinate_system)
            return True
        if element_type in {"images", "labels"} and isinstance(
            value, (DataArray, DataTree)
        ):
            _validate_transform_attrs(value, coordinate_system)
            return True
        if element_type == "points" and isinstance(value, dd.DataFrame):
            _validate_transform_attrs(value, coordinate_system)
            return True
        return False

    @staticmethod
    def _normalize_to_none(
        element_type: str, sample_specs: Optional[Mapping[str, Any]] = None
    ) -> dict[Any, dict[str, Any]]:
        """Normalize None or empty values to appropriate empty dicts."""
        if sample_specs is not None or element_type == "samples":
            return {None: {}}
        return {}

    def _assign_direct_element(
        self,
        element_type: str,
        value: Any,
        key: str = "0",
        sampleid: str | None = None,
        sample_specs: Optional[Mapping[str, Any]] = None,
    ) -> str:
        """Register a direct element and optionally attach sample specs."""
        register = sample_specs is not None
        element_key = self._direct_element_key(
            element_type, key, sampleid, register
        )
        if element_key in self.sdata:
            raise ValueError(f"Element key {element_key!r} already exists.")

        self.sdata[element_key] = value

        if register:
            sample_specs[element_key] = {element_type: {element_key: {}}}

        return element_key

    def _normalize_named_mapping_specs(
        self,
        element_type: str,
        value: Any,
        sampleid: str | None = None,
        sample_specs: Optional[Mapping[str, Any]] = None,
    ) -> dict[Any, dict[str, Any]]:
        """Normalize mapping-based named specs for samples or elements."""
        e = "" if element_type == "samples" else ", direct elements, "
        out = {}
        for key, spec in value.items():
            if spec is None:
                out[key] = {}
            elif element_type != "samples" and self.is_direct_element(
                element_type, spec, self._coordinate_system
            ):
                element_key = self._assign_direct_element(
                    element_type, spec, key, sampleid, sample_specs
                )
                if sample_specs is None:
                    out[element_key] = {}
            elif isinstance(spec, Mapping):
                out[key] = TargetSpecNormalizer().normalize_fields(spec)
            else:
                raise TypeError(
                    f"`{element_type}` mapping values must be mappings {e}"
                    f"or None; got {type(spec).__name__} for key {key!r}."
                )
        return out

    def _normalize_named_seq_specs(
        self,
        element_type: str,
        value: Any,
        sampleid: str | None = None,
        sample_specs: Optional[Mapping[str, Any]] = None,
    ) -> dict[Any, dict[str, Any]]:
        """Normalize sequence-based named specs for samples or elements."""
        e = "" if element_type == "samples" else ", direct elements, "
        out = {}
        for i, item in enumerate(value):
            if item is None:
                out.update(self._normalize_to_none(element_type, sample_specs))
            elif element_type != "samples" and self.is_direct_element(
                element_type, item, self._coordinate_system
            ):
                element_key = self._assign_direct_element(
                    element_type, item, str(i), sampleid, sample_specs
                )
                if sample_specs is None:
                    out[element_key] = {}
            elif isinstance(item, (str, int)):
                out[str(item)] = {}
            else:
                raise TypeError(
                    f"`{element_type}` sequence entries must be strings, "
                    f"{e}None, or integers; got {type(item).__name__}."
                )

        return out

    def normalize(
        self,
        element_type: str,
        value: str | Sequence[str] | Mapping[str, Any] | None,
        sampleid: str | None = None,
        sample_specs: Optional[Mapping[str, Any]] = None,
    ) -> dict[Any, dict[str, Any]]:
        """
        Normalize sample/element-like input to ``{name: spec}`` mappings.
        """
        if value is None or (
            isinstance(value, (list, Mapping)) and len(value) == 0
        ):
            return self._normalize_to_none(element_type, sample_specs)

        if isinstance(value, (int, str)):
            return {str(value): {}}

        if element_type != "samples" and self.is_direct_element(
            element_type, value, self._coordinate_system
        ):
            element_key = self._assign_direct_element(
                element_type, value, "0", sampleid, sample_specs
            )
            return {} if sample_specs is not None else {element_key: {}}
        if isinstance(value, Mapping):
            return self._normalize_named_mapping_specs(
                element_type, value, sampleid, sample_specs
            )

        if _is_seq(value):
            return self._normalize_named_seq_specs(
                element_type, value, sampleid, sample_specs
            )

        raise TypeError(
            f"`{element_type}` must be None, a string, a sequence of strings, "
            f"or a mapping; got {type(value).__name__}."
        )


class _ElementSpecResolver:
    """Resolve sample-level and element-level selection specs."""

    @staticmethod
    def merge_specs(
        *specs: Mapping[str, Any], element_type: str
    ) -> dict[str, Any]:
        """Merge mapping specs left-to-right while skipping ``None`` values."""
        out = {}
        #
        invalid_keys = [
            key
            for key in SDCONST.MODEL_TO_ELEMENT_TYPE.values()
            if key != element_type
        ]
        #
        for spec in specs:
            for key, value in spec.items():
                if value is not None and key not in invalid_keys:
                    out[key] = value
        #
        return out

    @staticmethod
    def split_sample_spec(
        element_type: str,
        sampleid: str | None,
        sample_spec: Mapping[str, Any],
    ) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
        """Split sample-level fields from nested element-specific settings."""
        #
        sample_spec = dict(sample_spec)
        nested_raw = sample_spec.pop(element_type, None)
        nested = _NamedSpecNormalizer().normalize(
            element_type, nested_raw, sampleid=sampleid
        )
        return sample_spec, nested

    def resolve_sample_spec(
        self,
        element_type: str,
        sampleid: str | None,
        base: Mapping[str, Any],
        sample_spec: Mapping[str | None, Mapping[str, Any]],
        element_specs: Mapping[str, Mapping[str, Any]],
    ) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
        """
        Resolve one sample/element pair using precedence-aware merging.

        Precedence order (lowest to highest):
            1. Base spec (applies to all samples/elements)
            2. Sample-level spec (applies to all elements in one sample)
            3. Element-level spec (applies to one element across all samples)
            4. Sample-Element-level spec (applies to one element in one sample)
        """
        sample_base, sample_element_specs = self.split_sample_spec(
            element_type, sampleid, sample_spec
        )
        resolved_sample_spec = self.merge_specs(
            base, sample_base, element_type=element_type
        )

        if sample_element_specs:
            if set(element_specs) == {None}:
                selected_ids = set(sample_element_specs)
            else:
                selected_ids = set(element_specs) | set(sample_element_specs)
        else:
            selected_ids = set(element_specs)

        selected_element_specs = {
            element_id: self.merge_specs(
                element_specs.get(element_id, {}),
                sample_element_specs.get(element_id, {}),
                element_type=element_type,
            )
            for element_id in selected_ids
        }
        return resolved_sample_spec, selected_element_specs


class _ElementSelector:
    """Lookup concrete element keys from resolved selection specs."""

    _DEFAULT_SAMPLE_LABELS = {
        "images": "image",
        "labels": "labels",
        "shapes": None,
        "points": None,
        "tables": None,
    }

    def __init__(
        self,
        sdata: SpatialData,
        element_type: Optional[str],
        fallback_all: bool,
    ):
        self.sdata = sdata
        self.element_type = element_type
        self.fallback_all = fallback_all

    def valid_element_keys(self, element_type: str) -> list[str]:
        """
        Return available element keys for one ``SpatialData`` element type.
        """
        possible_elements = list(getattr(self.sdata, element_type).keys())
        if possible_elements:
            return possible_elements
        if self.element_type == element_type:
            raise ValueError(f"No {element_type} elements found in the data.")
        return []

    def safe_lookup_element(
        self, element_type: str, element_id: str | None, sampleid: str | None
    ) -> list[str]:
        """Lookup matching element keys using fallback label rules."""
        keys = self.valid_element_keys(element_type)
        fallback_label = self._DEFAULT_SAMPLE_LABELS[element_type]

        if element_id is not None:
            return lookup_element(
                keys,
                element_id,
                sampleid=sampleid,
                exclusive_label=True,
                expected=1,
            )
        if sampleid is not None:
            return lookup_element(keys, fallback_label, sampleid=sampleid)
        if fallback_label is not None:
            return lookup_element(keys, fallback_label)
        if self.fallback_all:
            return list(keys)
        return []
