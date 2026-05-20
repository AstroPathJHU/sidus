"""
Defines Element Specification classes and related utilities for parsing.
"""

from collections.abc import Mapping
from dataclasses import (
    MISSING,
    dataclass,
    field,
    fields as dataclass_fields,
    Field,
)
from enum import Enum
from typing import Any, Self, Callable, Mapping as MappingType, Sequence

from anndata import AnnData

from sidus.shared._constants import SpatialDataCONST as SDCONST
from sidus.tools._utils import _is_seq
from sidus.tools.sdata_utils import (
    _get_table_value_key,
    _validate_coordinate_system_consistency,
    get_sidus_keys,
    BBox,
)


class DataElementType(str, Enum):
    """Types of spatialdata elements."""

    IMAGES = "images"
    LABELS = "labels"
    SHAPES = "shapes"
    POINTS = "points"
    TABLES = "tables"


ALL_ELEMENT_TYPES = [DataElementType(e) for e in SDCONST.ELEMENT_TYPES]


def _field_default(f: Field) -> Any:
    """
    Helper to get the default value of a dataclass field.

    This handles both default values and default factories.

    Args:
        f: The dataclass field to get the default value for.
    """
    if f.default is not MISSING:
        return f.default

    if f.default_factory is not MISSING:
        return f.default_factory()

    return None


@dataclass
class TargetConfig:
    """
    Represent one normalized target-selection specification.

    The outer mapping key corresponds to the requested table key (for example
    a column/group key). This object stores how that key should be resolved,
    including optional table context and lookup modifiers.
    """

    vals_key: str = field(default="vals", init=False, repr=False)

    key: str
    vals: Any = None
    layer_name: str | None = None
    var_column: str | None = None
    table_name: str | None = None
    dtype: str | None = None
    instance_key: str | tuple[str, str] | None = None
    kwargs: dict[str, Any] = field(default_factory=dict)

    def __init__(self, key: str, **kwargs: Any) -> None:
        #
        kwargs = dict(kwargs)
        self.key = key
        #
        for f in dataclass_fields(self):
            if f.name in {"vals_key", "key", "vals"}:
                continue
            if f.name in kwargs:
                setattr(self, f.name, kwargs.pop(f.name))
            else:
                setattr(self, f.name, _field_default(f))
        #
        self.kwargs.update(kwargs)
        self.vals = self._get_vals(key)

    def __str__(self) -> str:
        o = "TargetConfig:\n"
        for fld, value in self.to_dict().items():
            if value is not None:
                o += f"\t{fld}={value!r},\n"
        return o

    def _get_vals(self, key: str) -> Any:
        """
        Get the explicit target values for this config.

        This is a helper to resolve the actual target values when aliases are
        used in the input config.
        """
        has_vals_key = self.vals_key in self.kwargs
        has_key_alias = key in self.kwargs
        #
        if has_vals_key and has_key_alias:
            if self.kwargs[self.vals_key] != self.kwargs[key]:
                raise ValueError(
                    f"Target config for {key!r} received both "
                    f"{self.vals_key!r} and key alias {key!r} "
                    "with different values."
                )

            vals = self.kwargs.pop(self.vals_key)
            self.kwargs.pop(key)
            return vals
        if has_vals_key:
            return self.kwargs.pop(self.vals_key)
        if has_key_alias:
            return self.kwargs.pop(key)
        return None

    def to_dict(self) -> dict[str, Any]:
        """
        Convert this config to a plain dictionary representation.
        """
        out = {
            "key": self.key,
            self.vals_key: self.vals,
            "layer_name": self.layer_name,
            "var_column": self.var_column,
            "table_name": self.table_name,
        }

        out = {k: v for k, v in out.items() if v is not None}
        out.update(self.kwargs)
        return out

    def validate_dtype(self, table: AnnData) -> bool:
        """
        Validate that the resolved data key has an appropriate dtype passed
        """
        if self.dtype is None:
            return True
        keys = get_sidus_keys(table)
        if self.dtype != keys[0]:
            return False
        return True

    def get_table_target_keys(
        self, element_id: str, table: AnnData, strict: bool = False
    ) -> str | None:
        """
        Resolve the likely data key in ``table`` represented by this config.
        """
        if self.table_name is not None and self.table_name != element_id:
            return None
        if not self.validate_dtype(table):
            return None
        return _get_table_value_key(table, self.key, self.var_column, strict)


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


@dataclass
class ElementRequest:
    """
    Type-agnostic request created from user input before sdata lookup.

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

    def applies_to_sample(self, sampleid: str | None) -> bool:
        """
        Check if this request applies to a given sample ID.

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
        """
        Merge two requests. ``other`` takes precedence.
        """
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

        if sampleid is not None and request.sampleid is not None:
            if str(request.sampleid) != str(sampleid):
                raise ValueError(
                    f"Element request {name!r} is being resolved under sample "
                    f"{sampleid!r}, but requested sampleid "
                    f"{request.sampleid!r}."
                )

        return request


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

    def extend(self, other: Self) -> None:
        """Merge another request set into this one.

        Later non-``None`` values override earlier values for shared config
        keys.
        """
        for sampleid, config in other.sample_base.items():
            out = dict(self.sample_base.get(sampleid, {}))
            for key, value in config.items():
                if value is not None:
                    out[key] = value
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
        element_type = element_request.element_type
        sample_type = sample_request.element_type
        return (
            element_type is None
            or sample_type is None
            or element_type == sample_type
        )

    def requests_for_sample(
        self,
        sampleid: str | None,
        element_type: DataElementType | None = None,
    ) -> list["ResolvedCandidate"]:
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

    @staticmethod
    def _merge_candidate(
        *,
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

    def _with_missing_type_defaults(
        self,
        *,
        sampleid: str | None,
        candidates: list["ResolvedCandidate"],
        sample_default: ElementRequest | None,
        element_type: DataElementType | None,
    ) -> list["ResolvedCandidate"]:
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


@dataclass(frozen=True)
class ResolvedCandidate:
    """Merged resolution candidate for one sample scope."""

    element_request: ElementRequest | None
    sample_request: ElementRequest | None
    request: ElementRequest


@dataclass(init=False)
class BaseElement:
    """
    Resolved typed element config.

    element_id is the actual resolved sdata key.
    requested_element_id preserves the original requested selector.
    """

    name: str
    element_id: str
    element_type: DataElementType
    sampleid: str | None = None
    kwargs: dict[str, Any] = field(default_factory=dict)

    def __init__(
        self,
        name: str,
        element_id: str,
        element_type: DataElementType,
        sampleid: str | None = None,
        **kwargs: Any,
    ):
        """
        Initialize a typed element config.

        Recognized dataclass fields are assigned directly. Unrecognized values
        are stored in ``self.kwargs``.

        Values passed explicitly as keyword arguments override values present
        in the ``kwargs`` mapping.
        """
        #
        self.name = name
        self.element_id = element_id
        self.element_type = element_type
        self.sampleid = sampleid
        #
        kwargs = dict(kwargs or {})
        #
        for f in dataclass_fields(self):
            if f.name in {"name", "element_id", "element_type", "sampleid"}:
                continue
            if f.name in kwargs:
                setattr(self, f.name, kwargs.pop(f.name))
            else:
                setattr(self, f.name, _field_default(f))
        #
        self.kwargs.update(kwargs)
        self._validate()

    @classmethod
    def from_request(
        cls,
        element_id: str,
        element_type: DataElementType,
        request: ElementRequest,
        **kwargs: MappingType[str, Any],
    ) -> Self:
        """
        Construct an element from a resolved element ID and type.
        """
        return cls(
            name=request.name,
            element_id=element_id,
            element_type=element_type,
            sampleid=request.sampleid,
            **kwargs,
        )

    def _validate(self) -> None:
        """
        Validate that this element config has the required fields for its type.
        """
        if self.element_type not in DataElementType:
            raise ValueError(
                f"Invalid element type {self.element_type!r} for element "
                f"{self.name!r} with ID {self.element_id!r}."
            )


@dataclass(init=False)
class SpatialElement(BaseElement):
    """
    Config for spatially-resolved elements with common spatial context args.
    """

    bbox: (
        BBox
        | dict[str, float | tuple[float, float]]
        | tuple[float, float, float, float]
        | tuple[float, float, float, float, float, float]
        | None
    ) = None
    coordinate_system: str | bool | None = None

    def _validate(self) -> None:
        super()._validate()
        if self.element_type == DataElementType.TABLES:
            raise ValueError(
                f"Spatial element {self.name!r} has invalid type "
                f"{self.element_type!r}. Cannot be "
                f"{DataElementType.TABLES!r}."
            )
        self.bbox = BBox.from_input(self.bbox)


@dataclass(init=False)
class RasterElement(SpatialElement):
    """Specification for raster-based elements."""

    scale: int | str | None = None


@dataclass(init=False)
class ImagesElement(RasterElement):
    """Specification for image-based elements."""

    channels: str | int | Sequence[str | int] | None = None


@dataclass(init=False)
class LabelsElement(RasterElement):
    """Specification for label-based elements."""


@dataclass(init=False)
class ShapesElement(SpatialElement):
    """Specification for shape-based elements."""

    column: MappingType[str, TargetConfig] | None = None
    groups: MappingType[str, TargetConfig] | None = None
    table_name: str | None = None
    instance_key: str | None = None


@dataclass(init=False)
class PointsElement(SpatialElement):
    """Specification for point-based elements."""

    column: MappingType[str, TargetConfig] | None = None
    groups: MappingType[str, TargetConfig] | None = None
    table_name: str | None = None
    instance_key: str | tuple[str, str] | None = None


@dataclass(init=False)
class TablesElement(BaseElement):
    """Specification for table-based elements."""

    column: MappingType[str, TargetConfig] | None = None
    groups: MappingType[str, TargetConfig] | None = None
    layer_name: str | None = None
    dtype: str | None = None

    def validate_dtype(self, table: AnnData) -> None:
        """
        Validate that the resolved data key has an appropriate dtype passed
        """
        if self.dtype is None:
            return True
        keys = get_sidus_keys(table)
        if self.dtype != keys[0]:
            return False
        return True


ELEMENT_CONFIG_CLASSES = {
    DataElementType.IMAGES: ImagesElement,
    DataElementType.LABELS: LabelsElement,
    DataElementType.SHAPES: ShapesElement,
    DataElementType.POINTS: PointsElement,
    DataElementType.TABLES: TablesElement,
}


@dataclass
class SpatialContext:
    """
    Final shared/default spatial context after element resolution.

    Element-specific overrides should live on the config. Shared defaults live
    here.
    """

    bbox: (
        BBox
        | dict[str, float | tuple[float, float]]
        | tuple[float, float, float, float]
        | tuple[float, float, float, float, float, float]
        | None
    ) = None
    coordinate_system: str | bool | None = None
    scale: str | int | None = None
    bounds: (
        BBox
        | dict[str, float | tuple[float, float]]
        | tuple[float, float, float, float]
        | tuple[float, float, float, float, float, float]
        | None
    ) = None

    def __post_init__(self) -> None:
        self.bbox = BBox.from_input(self.bbox)
        self.bounds = BBox.from_input(self.bounds)

    @classmethod
    def from_resolved_elements(
        cls,
        sdata,
        elements: Sequence[BaseElement],
        context: Self,
    ) -> Self:
        """
        Finalize shared context after elements are resolved.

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
            scale=context.scale,
            bounds=None,
        )


class UpdateScope(str, Enum):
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
