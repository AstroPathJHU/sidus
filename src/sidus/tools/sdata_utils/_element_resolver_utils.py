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
    BaseElement,
    ElementRequest,
    DataElementType,
    ELEMENT_SPEC_CLASSES,
    SpatialContext,
    TargetSpec,
)
from sidus.tools.sdata_utils._utils import (
    lookup_element,
    _validate_transform_attrs,
)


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

    def __init__(self, *, allow_list: bool = True):
        self.allow_list = allow_list

    @staticmethod
    def drop_empty_values(spec: MappingType[str, Any]) -> dict[str, Any]:
        """Drop keys whose values are ``None`` or empty container values."""
        return {
            key: value
            for key, value in spec.items()
            if value not in (None, {}, [])
        }

    def normalize_one(
        self, value: str | MappingType[str, Any], name: str
    ) -> dict[str, dict[str, Any]]:
        """
        Normalize one target specification entry.

        Examples:
            >>> n = TargetSpecNormalizer()
            >>> n.normalize_one("phenotype", name="groups")
            {"phenotype": TargetSpec(vals=None, vals_key="phenotype")}
        """
        if isinstance(value, str):
            out = {value: TargetSpec(key=value)}

        elif isinstance(value, Mapping):
            out = {}
            for key, spec in value.items():
                if isinstance(spec, TargetSpec):
                    out[str(key)] = spec
                elif isinstance(spec, Mapping):
                    out[str(key)] = TargetSpec(key=str(key), **spec)
                else:
                    out[str(key)] = TargetSpec(key=str(key), vals=spec)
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
        spec: MappingType[str, Any],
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

    def annotation(
        self,
        *,
        column=None,
        groups=None,
    ) -> dict[str, Any]:
        """Build a base normalized spec used during target-resolution merges."""
        spec = {
            "column": self.normalize(column, name="column"),
            "groups": self.normalize(groups, name="groups"),
        }

        return self.drop_empty_values(spec)

    def flatten(self, spec: MappingType[str, Any], name: str) -> dict[str, Any]:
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

    def get_table_target_specs(
        self,
        element_id: str,
        table: AnnData,
        target_specs: MappingType[str, MappingType[str, TargetSpec]],
        name: str,
    ) -> dict[str, TargetSpec]:
        """
        Resolve where keys come from in ``table`` and return the specs that do.

        Args:
            element_id: Element key used for error messages.
            table: Table to check for target keys.
            target_specs: Normalized target specs to check against ``table``.
            name: Top-level target field name for error messages.

        Returns:
            Subset of ``target_specs`` that can be resolved against ``table``
            with top-level numbered keys removed.
        """
        table_spec_matches = {}
        for numbered_key, numbered_spec in target_specs.items():
            #
            table_targets = {}
            for target_key, target_spec in numbered_spec.items():
                #
                data_key = target_spec.get_table_target_keys(element_id, table)
                if data_key is not None:
                    table_targets[target_key] = target_spec
                #
            if len(table_targets) == len(numbered_spec):
                table_spec_matches[numbered_key] = table_targets
        #
        return self.flatten(table_spec_matches, name=name)

    def get_table_target_fields(
        self,
        element_id: str,
        table: AnnData,
        target_specs: MappingType[str, MappingType[str, TargetSpec]],
        *,
        fields: Sequence[str] = ("column", "groups"),
    ) -> dict[str, dict[str, TargetSpec]]:
        """
        Extract target fields that can be resolved in ``table``.

        This is used to provide more specific error messages when requested
        targets cannot be found in a resolved table.
        """
        target_specs = dict(target_specs)

        for fld in fields:
            if fld in target_specs:
                target_specs[fld] = self.get_table_target_specs(
                    element_id, table, target_specs[fld], fld
                )

        return target_specs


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
        element_type = SDCONST.MODEL_TO_ELEMENT_TYPE[get_model(data)]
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
                SDCONST.ELEMENT_TYPES,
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
        element_type: str | None = None,
        coordinate_system: str | bool | None = None,
    ):
        self.sdata = sdata
        self.element_type = element_type
        self._coordinate_system = coordinate_system
        self._target_spec_normalizer = TargetSpecNormalizer()

    @staticmethod
    def _direct_element_key(
        element_type: str | None,
        sampleid: str | None = None,
        key: str | int | None = None,
    ) -> str:
        """Build a stable key for a direct element assignment."""
        key = "0" if key is None else key
        key = str(key)
        element_type = "samples" if element_type is None else element_type
        #
        if not key.startswith(f"{element_type}_"):
            key = f"{element_type}_{key}"

        if sampleid is not None:
            key = f"{sampleid}_{key}"

        return key

    def get_element_type(self, value: Any) -> str | None:
        """Return the element type for a direct spatial element object."""

        if value is None or isinstance(value, str):
            return None
        if isinstance(value, AnnData):
            return "tables"
        if isinstance(value, (DataArray, DataTree, dd.DataFrame, GeoDataFrame)):
            _validate_transform_attrs(value, self._coordinate_system)
            return SDCONST.MODEL_TO_ELEMENT_TYPE[get_model(value)]
        return None

    def is_direct_element(
        self, value: Any, element_type: str | None = None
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
        element_type: str | None,
        sampleid: str | None = None,
        key: str | int | None = None,
    ) -> str:
        """Register a direct element and optionally attach sample specs."""
        if element_type is None:
            element_type = self.get_element_type(value)
        #
        element_key = self._direct_element_key(element_type, sampleid, key)
        if element_key in self.sdata:
            raise ValueError(f"Element key {element_key!r} already exists.")

        self.sdata[element_key] = value

        return element_key

    def _normalize_one_named_spec(
        self,
        value: Any | None,
        element_type: str | None,
        sampleid: str | None,
        key: str | int | None,
        as_mapping: bool = True,
    ) -> ElementRequest:
        """
        Normalize mapping-based named specs for samples or elements.

        Always return an ElementRequest, but when ``as_mapping=False``, use the
        value itself as the request name when it is a string or int, rather than
        using the mapping key as the name. This allows for more flexible parsing
        of list/tuple-based specs that do not have explicit names.
        """
        key = str(key) if key is not None else None
        sampleid = str(sampleid) if sampleid is not None else None
        if value is None:
            return ElementRequest(
                name=key,
                element_id=key if sampleid is None else None,
                element_type=element_type or self.element_type,
                sampleid=sampleid,
                kwargs={},
            )
        #
        if self.is_direct_element(value, element_type):
            element_id = self._assign_direct_element(
                value, element_type, sampleid, key
            )
            # keys are only used for lookup when element_id is None,
            # so we can set the name to the key for better error
            # messages, but only when the
            if element_type is not None and sampleid is None:
                sampleid = element_id
            return ElementRequest(
                name=key,
                element_id=element_id,
                element_type=element_type or self.element_type,
                sampleid=sampleid,
                kwargs={},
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
                kwargs=self._target_spec_normalizer.normalize_fields(value),
            )
        if isinstance(value, (str, int)):
            return ElementRequest(
                name=key if as_mapping else str(value),
                element_id=str(value),
                element_type=element_type or self.element_type,
                sampleid=sampleid,
            )
        raise TypeError(
            f"`{element_type}` values must be mappings, str, int, "
            f"direct elements, or None; got {type(value).__name__} "
            f"for key {key!r}."
        )

    def normalize(
        self,
        value: str | Sequence[str] | MappingType[str, Any] | None,
        element_type: str | None = None,
        sampleid: str | None = None,
    ) -> list[ElementRequest]:
        """
        Normalize sample/element-like input to list of mappings.
        """
        if isinstance(value, Mapping) and not isinstance(value, DataTree):
            out = []
            for key, val in value.items():
                out.append(
                    self._normalize_one_named_spec(
                        val, element_type, sampleid, key
                    )
                )
            return out

        if _is_seq(value):
            out = []
            for key, val in enumerate(value):
                out.append(
                    self._normalize_one_named_spec(
                        val, element_type, sampleid, key, False
                    )
                )
            return out
        return [
            self._normalize_one_named_spec(value, element_type, sampleid, None)
        ]

    def normalize_samples(
        self, value: str | int | Sequence[str] | MappingType[str, Any] | None
    ) -> tuple[dict[str, Any], dict[str, dict[str, ElementRequest]]]:
        """Normalize sample specs."""
        if value is None:
            return {}, {}
        #
        if isinstance(value, Mapping):
            value = dict(value)
            sample_elements = {}
            samples_base = {}
            #
            for sample, spec in value.items():
                spec = {} if spec is None else spec
                #
                if isinstance(spec, Mapping) and not isinstance(spec, DataTree):
                    spec = dict(spec)
                    elements = spec.pop("elements", None)
                else:
                    elements = spec
                    spec = {}
                #
                resolved_elements = self.normalize(elements, sampleid=sample)
                sample_elements[sample] = {r.name: r for r in resolved_elements}
                samples_base[sample] = (
                    self._target_spec_normalizer.normalize_fields(spec)
                )
            return samples_base, sample_elements
        #
        value = [value] if isinstance(value, (str, int)) else value
        #
        if _is_seq(value):
            if all(v is None or isinstance(v, (str, int)) for v in value):
                resolved_elements = [
                    self.normalize(value=None, sampleid=s)[0] for s in value
                ]
            else:
                resolved_elements = self.normalize(value)
                if any(r.sampleid is None for r in resolved_elements):
                    raise ValueError(
                        "When sampleids are provided as a list/tuple of "
                        "mappings, each entry must have a sampleid specified "
                        "in the mapping or as a top-level key; found no "
                        "sampleid values in the provided specs."
                    )
            #
            sample_elements = {
                r.sampleid: {r.name: r} for r in resolved_elements
            }
            return {}, sample_elements
        #
        raise TypeError(
            "Sample specs must be a mapping, string, int, list/tuple, or "
            f"None; got {type(value).__name__}."
        )

    def normalize_elements(
        self, value: MappingType[str, Any] | None
    ) -> tuple[list[ElementRequest], set[str | None]]:
        """Normalize element specs."""
        if value is None:
            return [], set()
        # This is already parsed by the ElementInputParser to a dict
        # of element_type to the input request.
        value = dict(value)
        element_specs: list[ElementRequest] = []
        for element_type, element in value.items():
            if (
                self.element_type is not None
                and element_type != self.element_type
            ):
                continue
            if element is not None:
                element_specs.extend(self.normalize(element, element_type))
        #
        element_samples = {
            s.sampleid for s in element_specs if s.sampleid is not None
        }
        #
        return element_specs, element_samples


class _ElementSpecResolver:
    """Resolve sample-level and element-level selection specs."""

    def __init__(self, element_type: str | None = None):
        self.element_type = element_type

    @staticmethod
    def _request_key(
        request: ElementRequest,
    ) -> tuple[str | None, DataElementType | None]:
        """Return the per-type identity for a request."""
        return request.name, request.element_type

    @staticmethod
    def _is_default_sample_request(request: ElementRequest | None) -> bool:
        """Return True when request only defines sample scope defaults."""
        if request is None:
            return False
        return request.name is None and request.element_id is None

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
    def applies_to_sample(
        element_spec: ElementRequest, sampleid: str | None
    ) -> bool:
        """
        Global element specs with no sampleid apply to all samples.

        Global element specs with sampleid apply only to that sample.
        """
        if element_spec.sampleid is None:
            return True

        if sampleid is None:
            return False

        return str(element_spec.sampleid) == str(sampleid)

    @staticmethod
    def merge_requests(
        name: str,
        sampleid: str | None,
        element_request: ElementRequest | None,
        sample_request: ElementRequest | None,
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
        self, sampleid, out, sample_default
    ) -> list:
        #
        for element_type in SDCONST.ELEMENT_TYPES:
            #
            if (
                self.element_type is not None
                and element_type != self.element_type
            ):
                continue
            #
            if not any(spec[2].element_type == element_type for spec in out):
                merged = self.merge_requests(
                    None,
                    sampleid,
                    ElementRequest(element_type=element_type),
                    sample_default,
                )
                #
                out.append((None, sample_default, merged))
        #
        return out

    def requests_for_sample(
        self,
        sampleid: str | None,
        element_specs: list[ElementRequest],
        sample_elements: dict[str | None, ElementRequest],
    ) -> list[
        tuple[ElementRequest | None, ElementRequest | None, ElementRequest]
    ]:
        """
        Build merged request candidates for one sample.

        Returns tuples of
        ``(element_request, sample_request, merged_request)``.
        """
        #
        applicable_elements = [
            spec for spec in element_specs if spec.applies_to_sample(sampleid)
        ]
        #
        sample_elements = dict(sample_elements or {})
        #
        sample_default = sample_elements.get(None)
        sample_named = {
            k: v for k, v in sample_elements.items() if k is not None
        }
        #
        out = []
        used_element_keys = set()
        used_sample_names = set()

        # 1) Match sample-element requests with global element requests by
        # name first, then by element selector. The selector fallback handles
        # scalar global element requests, whose normalized name may be None.
        for name, sample_request in sample_named.items():
            element_request = [
                spec
                for spec in applicable_elements
                if spec.name == name
                and self._element_types_match(spec, sample_request)
            ]
            if len(element_request) == 0:
                element_request = [
                    spec
                    for spec in applicable_elements
                    if spec.element_id == sample_request.element_id
                    and self._element_types_match(spec, sample_request)
                ]
            if len(element_request) > 1:
                raise ValueError(
                    f"Multiple global element requests match sample request "
                    f"{sample_request} for sample {sampleid!r} with name "
                    f"{name!r}; unable to resolve which to merge. Matching "
                    f"requests: {element_request}"
                )
            element_request = next(iter(element_request), None)
            merged = self.merge_requests(
                name, sampleid, element_request, sample_request
            )
            out.append((element_request, sample_request, merged))
            used_sample_names.add(name)
            if element_request is not None:
                used_element_keys.add(self._request_key(element_request))

        # 2) Replicate unmatched global element requests across this sample
        # scope, applying sample-default scope overrides when present.
        # E.g. a global request for "image" would be applied to each sample,
        # but global request for "sample1_image" would only be applied to
        # "sample1".
        for er in applicable_elements:
            if self._request_key(er) in used_element_keys:
                continue
            if self._is_default_sample_request(sample_default):
                merged = self.merge_requests(
                    er.name, sampleid, er, sample_default
                )
                out.append((er, sample_default, merged))
            else:
                merged = self.merge_requests(er.name, sampleid, er, None)
                out.append((er, None, merged))
            used_element_keys.add(self._request_key(er))

        # 3) Keep any unmatched sample-named requests as standalone requests.
        for name, sample_request in sample_named.items():
            if name in used_sample_names:
                continue
            merged = self.merge_requests(name, sampleid, None, sample_request)
            out.append((None, sample_request, merged))

        return self._validate_output_element_type_requests(
            sampleid, out, sample_default
        )


class _ElementSelector:
    """Lookup concrete element keys from resolved selection specs."""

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
        element_type: str | None,
        context: SpatialContext | None = None,
        base_spec_kwargs: dict[str, Any] | None = None,
        column: str | Mapping[str, Any] | list | None = None,
        groups: str | Mapping[str, Any] | list | None = None,
        sample_specs: MappingType[str, dict[str, Any]] | None = None,
        strict: bool = False,
    ):
        self.sdata = sdata
        self.context = context or SpatialContext(bbox=None)
        self.element_type = element_type
        self.strict = strict
        #
        self._target_normalizer = TargetSpecNormalizer()
        self._base_spec_kwargs = dict(base_spec_kwargs or {})
        self._annotation = self._target_normalizer.annotation(
            column=column, groups=groups
        )
        self._sample_specs = sample_specs or {}

    @staticmethod
    def merge_specs(*specs: MappingType[str, Any] | None) -> dict[str, Any]:
        """
        Merge multiple sample/element specs with precedence for later specs.
        """
        out = {}
        for spec in specs:
            if not spec:
                continue
            for key, value in spec.items():
                if value is not None:
                    out[key] = value
        return out

    def valid_element_keys(self, element_type: DataElementType) -> list[str]:
        """
        Return available element keys for one ``SpatialData`` element type.
        """
        possible_elements = getattr(self.sdata, element_type)
        if possible_elements:
            return possible_elements
        if self.element_type == element_type:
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
            for et in SDCONST.ELEMENT_TYPES:
                out.extend(self.safe_lookup_element(et, element_id, sampleid))
            return out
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

    def parse_resolved_element_requests(
        self,
        element_id: str,
        sampleid: str | None,
        element_request: ElementRequest | None,
        sample_request: ElementRequest | None,
        request: ElementRequest,
    ) -> BaseElement | None:
        """
        Parse resolved element requests to typed element specs.

        This is used to convert resolved element requests to typed specs that
        can be used for downstream processing and error messages.
        """
        element = self.sdata[element_id]
        element_type = DataElementType(
            SDCONST.MODEL_TO_ELEMENT_TYPE[get_model(element)]
        )
        #
        if self.element_type is not None and element_type != self.element_type:
            return None
        #
        base_spec = dict(self._base_spec_kwargs.copy())
        if element_type != DataElementType.TABLES:
            base_spec["bbox"] = self.context.bbox
            base_spec["coordinate_system"] = self.context.coordinate_system
        #
        spec = self.merge_specs(
            base_spec,
            (
                self._annotation
                if element_type == DataElementType.TABLES
                else None
            ),
            element_request.kwargs if element_request else None,
            self._sample_specs.get(sampleid, {}),
            sample_request.kwargs if sample_request else None,
        )
        #
        if element_type == DataElementType.TABLES:
            #
            if spec.get("column", {}) or spec.get("groups", {}):
                spec = self._target_normalizer.get_table_target_fields(
                    element_id, element, spec
                )
                #
                if not spec.get("column", {}) and not spec.get("groups", {}):
                    return None
        #
        return self.to_typed_spec(element_id, element_type, request, **spec)

    def to_typed_spec(
        self,
        element_id: str,
        element_type: DataElementType,
        request: ElementRequest,
        **kwargs,
    ) -> BaseElement:
        """
        Convert resolved element requests to typed element specs.
        """
        spec_cls: BaseElement = ELEMENT_SPEC_CLASSES.get(element_type)
        if spec_cls is None:
            raise ValueError(f"Unsupported element type: {element_type!r}.")

        spec = spec_cls.from_request(
            element_id, element_type, request, **kwargs
        )
        #
        if element_type == DataElementType.TABLES and not spec.validate_dtype(
            self.sdata[element_id]
        ):
            return None
        return spec


def _validate_table_name_consistency(
    target_kwargs: dict[str, TargetSpec],
) -> str | None:
    """
    Validate that all requested targets point to a single table name.

    Returns:
        Resolved table name if provided by any target spec, else ``None``.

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
