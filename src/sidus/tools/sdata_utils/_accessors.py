"""
Helpers for interacting with :class:`~spatialdata.SpatialData`.
"""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Union, Optional, Any, TypeAlias

from anndata import AnnData
from geopandas import GeoDataFrame
from spatialdata import SpatialData
from spatialdata.models import (
    get_model,
    get_table_keys,
    TableModel,
    SpatialElement,
)
from xarray import DataArray, DataTree

from sidus.shared._constants import SpatialDataCONST as SDCONST
from sidus.shared._docs import _docstring
from sidus.tools.sdata_utils._accessors_utils import (
    TargetSpec,
    TargetSpecNormalizer,
    _NamedSpecNormalizer,
    _ElementInputParser,
    _ElementSpecResolver,
    _ElementSelector,
)
from sidus.tools.sdata_utils._utils import (
    _validate_coordinate_system_consistency,
)

ElementTypes: TypeAlias = Union[SpatialData, SpatialElement, AnnData]


@_docstring.interpd
class ElementHandler:
    """
    Select SpatialData elements by sample and element-specific constraints.

    Args:
        data: A :class:`~spatialdata.SpatialData`, SpatialElement, or
            :class:`~anndata.AnnData` instance containing elements.
        %(element_sampleid)s
        %(element_images_id)s
        %(element_labels_id)s
        %(element_shapes_id)s
        %(element_points_id)s
        %(element_table_name)s
        %(element_column)s
        %(element_groups)s
        %(element_coordinate_system)s
        element_type: One of ``"images"``, ``"labels"``, ``"shapes"``,
            ``"points"``, or ``"tables"``. When provided, restrict selection
            to that element type. If ``None``, all element types are resolved.
        fallback_all: If ``True``, return all elements of ``element_type`` when
            neither ``sampleid`` nor an element identifier is provided.

    %(sample_elements_support)s

    Examples:

        Use suffix matching with ``sampleid`` for one element type
        (also works across element types when ``element_type=None``).

        >>> handler = ElementHandler(
        ...     data=sdata,
        ...     sampleid="sampleA",
        ...     element_type="images",
        ...     images_element_id="hires",
        ... )
        >>> handler.elements
        ["sampleA_image_hires"]

        Use mapping-based element-id input with per-element specs
        and multiple samples.

        >>> handler = ElementHandler(
        ...     data=sdata,
        ...     element_type="shapes",
        ...     sampleid={
        ...         "A": {"images": ["hires"]},
        ...         "B": {"images": ["hires"]},
        ...     },
        ...     shapes_element_id={
        ...         "cells": {"foo": "bar"},
        ...     },
        ... )
        >>> handler.elements["A"]["shapes"]["A_shapes_cells"]["foo"]
        'bar'
        >>> sorted(handler.elements["A"]["images"])
        ["A_image_hires"]
        >>> sorted(handler.elements["B"]["images"])
        ["B_image_hires"]

    """

    def __init__(
        self,
        data: Optional[ElementTypes] = None,
        sampleid: Optional[Union[str, int]] = None,
        images_element_id: Optional[
            Union[str, list[str], DataArray, DataTree, Mapping[str, Any]]
        ] = None,
        labels_element_id: Optional[
            Union[str, list[str], DataArray, DataTree, Mapping[str, Any]]
        ] = None,
        shapes_element_id: Optional[
            Union[str, list[str], GeoDataFrame, Mapping[str, Any]]
        ] = None,
        points_element_id: Optional[
            Union[str, list[str], Any, Mapping[str, Any]]
        ] = None,
        table_name: Optional[
            Union[str, list[str], AnnData, Mapping[str, Any]]
        ] = None,
        column: Union[str, list, Mapping[str, Any], None] = None,
        groups: Union[Mapping[str, Any], list[Mapping[str, Any]], None] = None,
        coordinate_system: Optional[Union[str, bool]] = None,
        element_type: Optional[str] = None,
        fallback_all: bool = False,
    ):
        self.element_type: str | None = element_type
        """
        The element type this handler resolves for, or ``None`` for all.
        """
        self.input_coordinate_system: str | bool | None = coordinate_system
        """
        The coordinate system to validate for non-table elements.
        """
        #
        sdata, element_ids = _ElementInputParser().parse_input_data(
            data,
            images_element_id,
            labels_element_id,
            shapes_element_id,
            points_element_id,
            table_name,
            self.input_coordinate_system,
        )
        #
        self.sdata: SpatialData = sdata
        """
        The SpatialData instance this handler operates on.
        """
        self._target_normalizer = TargetSpecNormalizer()
        self._named_spec_normalizer = _NamedSpecNormalizer(
            self.sdata, self.input_coordinate_system
        )
        self._spec_resolver = _ElementSpecResolver()
        self._selector = _ElementSelector(
            self.sdata, self.element_type, fallback_all
        )
        base_spec = self._target_normalizer.base_spec(
            column=column, groups=groups
        )
        #
        sample_specs = self._named_spec_normalizer.normalize(
            "samples", sampleid
        )
        element_specs = {
            element: self._named_spec_normalizer.normalize(
                element, element_ids[element], sample_specs=sample_specs
            )
            for element in SDCONST.MODEL_TO_ELEMENT_TYPE.values()
        }
        #
        self.elements: defaultdict[str, dict[str, dict[str, Any]]] = (
            defaultdict(dict)
        )
        """
        The element keys that match selection criteria.

        Structured as a nested mapping of sample ID to element type to
        element key to resolved target spec.
        """
        self.parse_all_sample_elements(base_spec, sample_specs, element_specs)
        #
        self.validate_coordinate_system_consistency()

    @staticmethod
    def _normalize_filter_values(
        value: str | Sequence[str] | None,
    ) -> set[str] | set[None] | None:
        """
        Normalize scalar/list query inputs into a set for filtering.
        """
        if value is None:
            return None
        if isinstance(value, str):
            return {value}
        return set(value)

    @property
    def samples(self) -> list[str | None]:
        """
        Return selected sample identifiers.
        """
        return list(self.elements.keys())

    @property
    def element_types(self) -> list[str]:
        """
        Return element types with at least one selected element.
        """
        return sorted(
            {
                element_type
                for sample_elements in self.elements.values()
                for element_type, element_map in sample_elements.items()
                if element_map
            }
        )

    def _element_id(
        self,
        element_id: str,
        sampleid: str,
        element_type: str,
        include_objects: bool = False,
    ) -> dict[str, str]:
        """
        Construct element identifiers for suffix-based selection.

        For example, with sampleid="sampleA" and element_type="images", this
        would return {"images": "sampleA_image"} to be used for suffix-based
        matching against available element keys.
        """
        spec = {
            "element_id": element_id,
            "sampleid": sampleid,
            "element_type": element_type,
        }
        if include_objects:
            spec["element"] = self.sdata[element_id]
        return spec

    def _query_element(
        self,
        element_id: str,
        sampleid: str,
        element_type: str,
        spec: Any,
        as_objects: bool = False,
        include_specs: bool = False,
    ) -> Any:
        """
        Return a queried element value in the requested output format.

        If ``include_objects=False``, returns the resolved spec for the
        element. If ``include_objects=True``, returns a dict containing the
        resolved spec and the element object itself under the "element" key.

        Args:
            element_id: The element key to query.
            sampleid: The sample ID the element belongs to.
            element_type: The element type to which the element belongs.
            spec: The resolved target spec for the element.
            as_objects: Whether to return element objects instead of just
                their specs.
            include_specs: Whether to include the resolved specs in the output.
        """
        if not as_objects:
            return {
                **self._element_id(element_id, sampleid, element_type),
                **spec,
            }
        if include_specs:
            return {
                **self._element_id(element_id, sampleid, element_type, True),
                **spec,
            }
        return self.sdata[element_id]

    def query_elements(
        self,
        element_id: str | Sequence[str] | None = None,
        sampleid: str | Sequence[str] | None = None,
        element_type: str | Sequence[str] | None = None,
        *,
        as_objects: bool = False,
        include_specs: bool = False,
    ) -> dict[str | None, dict[str, dict[str, Any]]]:
        """
        Return nested elements filtered by id, sample, and/or type.

        The output format is a nested mapping of sampleid -> element type
        -> element id -> resolved spec, optionally including element objects
        under the "element" key.

        Args:
            element_id: Element id(s) to filter by. If ``None``, no filtering
                is applied on element ids.
            sampleid: Sample id(s) to filter by. If ``None``, no filtering is
                applied on sample ids.
            element_type: Element type(s) to filter by. If ``None``, no
                filtering is applied on element types.
            as_objects: Whether to return element objects instead of just
                their specs.
            include_specs: Whether to include the resolved specs in the output.

        Returns:
            A nested mapping of sampleid -> element type -> element id ->
            resolved spec, optionally including element objects
            under the "element" key.
        """
        id_filter = self._normalize_filter_values(element_id)
        sample_filter = self._normalize_filter_values(sampleid)
        type_filter = self._normalize_filter_values(
            element_type or self.element_type
        )

        return {
            sample: {
                etype: {
                    eid: self._query_element(
                        eid, sample, etype, spec, as_objects, include_specs
                    )
                    for eid, spec in element_map.items()
                    if id_filter is None or eid in id_filter
                }
                for etype, element_map in sample_elements.items()
                if type_filter is None or etype in type_filter
            }
            for sample, sample_elements in self.elements.items()
            if sample_filter is None or sample in sample_filter
        }

    def element_ids(
        self,
        element_id: str | Sequence[str] | None = None,
        sampleid: str | Sequence[str] | None = None,
        element_type: str | Sequence[str] | None = None,
        *,
        by_sample: bool = False,
    ) -> list[str] | dict[str | None, list[str]]:
        """
        Return element ids filtered by id, sample, and/or type.

        Args:
            element_id: Element id(s) to filter by. If ``None``, no filtering
                is applied on element ids.
            sampleid: Sample id(s) to filter by. If ``None``, no filtering is
                applied on sample ids.
            element_type: Element type(s) to filter by. If ``None``, no
                filtering is applied on element types.
            by_sample: Whether to return a mapping of sampleid to element ids
                instead of a flat list.

        Returns:
            A list of element ids matching the specified filters.
        """
        queried = self.query_elements(element_id, sampleid, element_type)
        if not by_sample:
            return [
                eid
                for sample_elements in queried.values()
                for element_map in sample_elements.values()
                for eid in element_map
            ]
        #
        return {
            sample: [
                eid
                for element_map in sample_elements.values()
                for eid in element_map
            ]
            for sample, sample_elements in queried.items()
        }

    def get_elements(
        self,
        element_id: str | Sequence[str] | None = None,
        sampleid: str | Sequence[str] | None = None,
        element_type: str | Sequence[str] | None = None,
        *,
        as_objects: bool = True,
        include_specs: bool = False,
        by_sample: bool = False,
    ) -> dict[str, Any] | dict[str | None, dict[str, dict[str, Any]]]:
        """
        Return element objects filtered by id, sample, and/or type.

        Args:
            element_id: Element id(s) to filter by. If ``None``, no filtering
                is applied on element ids.
            sampleid: Sample id(s) to filter by. If ``None``, no filtering is
                applied on sample ids.
            element_type: Element type(s) to filter by. If ``None``, no
                filtering is applied on element types.
            as_objects: Whether to return element objects instead of just
                their specs.
            include_specs: Whether to include the resolved specs in the output.
            by_sample: Whether to return a mapping of sampleid to element ids
                instead of a flat list.

        Returns:
            A nested mapping of sampleid -> element type -> element id ->
            element object, optionally including resolved specs under the
            "spec" key.
        """
        queried = self.query_elements(
            element_id,
            sampleid,
            element_type,
            as_objects=as_objects,
            include_specs=include_specs,
        )
        if not by_sample:
            return {
                eid: value
                for sample_elements in queried.values()
                for element_map in sample_elements.values()
                for eid, value in element_map.items()
            }
        # return as a mapping of tuple (sample, element_id) -> value
        return {
            (sample, eid): value
            for sample, sample_elements in queried.items()
            for element_map in sample_elements.values()
            for eid, value in element_map.items()
        }

    def get_element(
        self,
        element_id: str | None = None,
        sampleid: str | None = None,
        element_type: str | None = None,
        *,
        as_object: bool = True,
        include_specs: bool = False,
    ) -> Any | dict[str, Any]:
        """
        Get the image element to use

        Args:
            element_id: Element id to filter by. If ``None``, no filtering
                is applied on element ids.
            sampleid: Sample id to filter by. If ``None``, no filtering is
                applied on sample ids.
            element_type: Element type to filter by. If ``None``, no
                filtering is applied on element types.
            include_specs: Whether to include the resolved spec in the output.

        Returns:
            The element object matching the specified filters.
        """
        matches = self.get_elements(
            element_id,
            sampleid,
            element_type,
            as_objects=as_object,
            include_specs=include_specs,
        )
        if len(matches) == 0:
            raise ValueError(
                "No elements found matching the requested filters."
            )
        if len(matches) > 1:
            raise ValueError(
                "Multiple elements found. Please provide more specific "
                f"filters. Available elements: {list(matches.keys())}"
            )
        return next(iter(matches.values()))

    def parse_elements(
        self,
        element_type: str,
        sampleid: str | None,
        base_spec: Mapping[str, Any],
        raw_sample_spec: Mapping[str, Any],
        element_specs: Mapping[str, Mapping[str, Any]],
    ) -> dict:
        """
        Resolve and select one element group for one sample scope.

        This applies precedence rules across base, sample-level, and
        element-level specs, then resolves concrete element keys in
        :attr:`~.ElementHandler.sdata`.
        """

        sample_spec, element_specs = self._spec_resolver.resolve_sample_spec(
            element_type, sampleid, base_spec, raw_sample_spec, element_specs
        )
        #
        elements = {}
        #
        if self.element_type not in [element_type, None]:
            return elements
        #
        for requested_id, requested_spec in element_specs.items():
            #
            final_spec = self._spec_resolver.merge_specs(
                sample_spec, requested_spec, element_type=element_type
            )
            #
            matched_keys = self._selector.safe_lookup_element(
                element_type, requested_id, sampleid
            )
            #
            for key in matched_keys:
                if element_type == "tables":
                    obj = self.sdata[key]
                    if not self._target_normalizer.table_has_target_keys(
                        obj, final_spec.get("column"), final_spec.get("groups")
                    ):
                        continue
                elements[key] = self._target_normalizer.flatten_fields(
                    final_spec
                )
        return elements

    def parse_all_sample_elements(
        self,
        base_spec: Mapping[str, Any],
        sample_specs: Mapping[str, Mapping[str, Any]],
        element_specs: Mapping[str, Mapping[str, Any]],
    ):
        """
        Resolve and select elements for all samples and element types
        """
        for element in SDCONST.MODEL_TO_ELEMENT_TYPE.values():
            for sample, sample_spec in sample_specs.items():
                element_spec = element_specs[element]
                self.elements[sample][element] = self.parse_elements(
                    element, sample, base_spec, sample_spec, element_spec
                )

    def validate_coordinate_system_consistency(
        self, coordinate_system: Optional[Union[str, bool]] = None
    ):
        """
        Validate coordinate-system consistency across selected non-table items.

        Args:
            coordinate_system: Optional override for coordinate-system
                validation. If ``None``, uses the handler input value.
        """
        coordinate_system = (
            coordinate_system
            if coordinate_system is not None
            else self.input_coordinate_system
        )
        #
        elements = [
            e
            for e in self.element_ids()
            if get_model(self.sdata[e]) != TableModel
        ]
        #
        if coordinate_system is False or len(elements) == 0:
            cs = None
        else:
            cs = _validate_coordinate_system_consistency(
                self.sdata,
                elements=elements,
                coordinate_system=coordinate_system,
            )
        self.coordinate_system = cs[0] if isinstance(cs, list) else cs


@_docstring.interpd
class AnnotatedElementHandler(ElementHandler):
    """
    Resolve annotated shapes/points selections and table-derived filters.

    Args:
        data: A :class:`~spatialdata.SpatialData` or direct element object
            containing selectable elements.
        %(element_sampleid)s
        %(element_shapes_id)s
        %(element_points_id)s
        %(element_coordinate_system)s
        %(annotated_element_column)s
        %(element_groups)s
        element_type: Element type to resolve for annotation-aligned filters.
            Must be ``"shapes"`` or ``"points"``.
        %(set_table_annotation_target)s

    .. note::

        ``column`` and ``groups`` may be provided globally or inside
        mapping-based ``sampleid`` / element-id specifications. Mapping-derived
        filters follow the same precedence order as element selection, with
        later scopes overriding earlier scopes.

        Top-level list inputs for ``column`` or ``groups`` are interpreted as
        separate annotation relationships. Column and group lists do not need
        to be positionally aligned on input; each entry is resolved
        independently to the selected shapes/points directly or through
        compatible annotating tables.
    """

    def __init__(
        self,
        data: Union[SpatialData, GeoDataFrame, Any],
        sampleid: Optional[Union[str, int]] = None,
        shapes_element_id: Optional[Union[str, list[str], GeoDataFrame]] = None,
        points_element_id: Optional[Union[str, list[str], Any]] = None,
        coordinate_system: Optional[Union[str, bool]] = None,
        column: Union[str, list, Mapping[str, Any], None] = None,
        groups: Union[Mapping[str, Any], list[Mapping[str, Any]], None] = None,
        element_type: str = "shapes",
        set_table_annotation_target: bool = False,
    ):
        if element_type not in {"shapes", "points"}:
            raise ValueError(
                "`element_type` must be either 'shapes' or 'points' for "
                "AnnotatedElementHandler."
            )

        self._set_table_annotation_target = set_table_annotation_target

        super().__init__(
            data=data,
            element_type=element_type,
            sampleid=sampleid,
            shapes_element_id=shapes_element_id,
            points_element_id=points_element_id,
            coordinate_system=coordinate_system,
        )
        #
        self._shape_target_normalizer = TargetSpecNormalizer(allow_list=True)
        self._parse_filter_input(column, groups)
        self._parse_selected_element_specs()
        self.element_filters = self._build_element_filters_view()

    def _validate_table_name_consistency(
        self,
        target_columns: list[str],
        target_kwargs: dict[str, TargetSpec],
    ) -> tuple[Optional[str], list[Optional[str]]]:
        """
        Validate that all requested targets point to a single table name.

        Returns:
            Resolved table name if provided by any target spec, else ``None``.

        Raises:
            ValueError: If requested targets reference multiple table names.
        """
        table_names = {
            t.table_name
            for t in target_kwargs.values()
            if t.table_name is not None
        }

        if len(table_names) > 1:
            raise ValueError(
                f"All requested columns must resolve against the same table, "
                f"got multiple table names: {sorted(table_names)} "
                f"for columns {target_columns}."
            )
        return next(iter(table_names), None)

    def _get_candidate_annotation_targets(
        self,
        tables_elements: dict[str, AnnData],
        candidate_elements: list[str],
    ) -> tuple[list, list]:
        """
        Collect candidate annotation targets from selected tables.

        Candidates are grouped by stronger region-key matches and fallback
        instance-key matches.
        """
        region_keys = []
        instance_keys = []

        for c_table_name in tables_elements:
            table = self.sdata[c_table_name]
            regions, region_key, instance_key = get_table_keys(table)

            instance_matches = []
            for e_key in candidate_elements:
                element = self.sdata[e_key]
                if (
                    instance_key in element.columns
                    or instance_key in element.index.names
                ):
                    instance_matches.append(e_key)

            if len(instance_matches) == 0:
                continue

            element_matches = [
                e_key for e_key in instance_matches if e_key in regions
            ]

            if len(element_matches) == 1:
                region_keys.append(
                    (c_table_name, element_matches[0], region_key, instance_key)
                )
                continue

            if len(element_matches) > 1:
                raise ValueError(
                    f"Table {c_table_name!r} maps to multiple selected "
                    f"elements via regions: {element_matches}."
                )

            if len(instance_matches) == 1:
                instance_keys.append(
                    (
                        c_table_name,
                        instance_matches[0],
                        region_key,
                        instance_key,
                    )
                )
        return region_keys, instance_keys

    def _set_annotation_target(
        self,
        table_name: str,
        element_key: str,
        region_key: Optional[str],
        instance_key: Optional[str],
    ):
        """
        Set table annotation target metadata when enabled by configuration.
        """
        if self._set_table_annotation_target:
            table = self.sdata[table_name]
            regions, _, _ = get_table_keys(table)
            if element_key not in regions:
                self.sdata.set_table_annotates_spatialelement(
                    table_name,
                    element_key,
                    region_key=region_key,
                    instance_key=instance_key,
                )

    def _get_annotation_target_from_tables(
        self,
        target_columns: list[str],
        target_kwargs: dict[str, TargetSpec],
        sampleid: str | None,
        candidate_elements: list[str],
    ) -> tuple[str, str]:
        """
        Resolve table and target element for table-derived filter keys.

        Resolution priority:
            1. Prefer explicit region key matches in tables
            2. Fall back to instance-key matches only if no explicit region key
               matches are found for any candidate tables.
        """
        table_name = self._validate_table_name_consistency(
            target_columns, target_kwargs
        )

        tables_elements = ElementHandler(
            data=self.sdata,
            element_type="tables",
            sampleid=sampleid,
            table_name=table_name,
            column=target_kwargs,
            fallback_all=True,
        ).element_ids()

        if len(tables_elements) == 0:
            raise ValueError(
                f"No tables found matching sampleid {sampleid}, "
                f"table_name={table_name}, columns={target_columns}."
            )

        region_keys, instance_keys = self._get_candidate_annotation_targets(
            tables_elements, candidate_elements
        )

        candidates = region_keys if len(region_keys) > 0 else instance_keys

        if len(candidates) == 0:
            raise ValueError(
                f"Could not resolve a unique table/shape target for sampleid "
                f"{sampleid}, table_name={table_name}, "
                f"columns={target_columns}. "
                f"No valid region-key or instance-key matches were found."
            )

        if len(candidates) > 1:
            match_type = (
                "region-key" if len(region_keys) > 0 else "instance-key"
            )
            raise ValueError(
                f"Multiple {match_type} matches found for sampleid "
                f"{sampleid}, table_name={table_name}, "
                f"columns={target_columns}. "
                f"Matches: {[(c[0], c[1]) for c in candidates]}."
            )
        #
        out_table_name, element_key, region_key, instance_key = candidates[0]
        self._set_annotation_target(
            out_table_name, element_key, region_key, instance_key
        )
        return out_table_name, element_key

    def _resolve_direct_element_matches(
        self, keys: list[str], candidate_elements: list[str]
    ) -> list[str]:
        """
        Find selected elements that directly contain all requested keys.
        """
        matched = []
        key_set = set(keys)
        for element_key in candidate_elements:
            element = self.sdata[element_key]
            element_columns = set(element.columns)
            element_idx_names = {
                x for x in element.index.names if x is not None
            }
            if key_set.issubset(element_columns | element_idx_names):
                matched.append(element_key)
        return matched

    def _assign_filter_target(
        self,
        val_name: str,
        spec: dict[str, TargetSpec] | TargetSpec,
        sampleid: str | None,
        candidate_elements: list[str],
        base_spec: bool = True,
    ):
        """
        Assign one normalized filter specification to resolved targets.
        """
        keys = list(spec.keys())
        direct_matches = self._resolve_direct_element_matches(
            keys, candidate_elements
        )
        if direct_matches:
            for element_key in direct_matches:
                target = self.elements[sampleid][self.element_type][element_key]
                if val_name in target and base_spec:
                    continue
                target[val_name] = spec
            return

        table_name, annotation_target = self._get_annotation_target_from_tables(
            keys, spec, sampleid, candidate_elements
        )
        for v in spec.values():
            v.table_name = table_name
        target = self.elements[sampleid][self.element_type][annotation_target]
        if val_name in target and base_spec:
            return
        target[val_name] = spec

    def _parse_filter_input(self, column, groups):
        """
        Normalize ``column`` / ``groups`` and dispatch filter assignments.
        """
        column_specs = self._shape_target_normalizer.normalize(column, "column")
        group_specs = self._shape_target_normalizer.normalize(groups, "groups")

        sample_candidates = self.element_ids(by_sample=True)
        for spec in column_specs.values():
            for sampleid, candidates in sample_candidates.items():
                self._assign_filter_target("column", spec, sampleid, candidates)

        for spec in group_specs.values():
            for sampleid, candidates in sample_candidates.items():
                self._assign_filter_target("groups", spec, sampleid, candidates)

    def _parse_selected_element_specs(self) -> None:
        """Apply resolved sample/element mapping specs to selected elements."""
        for sample, sample_elements in self.elements.items():
            element_specs = sample_elements.get(self.element_type)
            for element_key, resolved_spec in element_specs.items():
                #
                spec = resolved_spec.get("column", {})
                if spec:
                    self._assign_filter_target(
                        "column", spec, sample, [element_key], base_spec=False
                    )
                else:
                    element = self.sdata[element_key]
                    default_idx = element.index.names[0]
                    resolved_spec["column"] = {
                        default_idx: TargetSpec(key=default_idx)
                    }
                #
                spec = resolved_spec.get("groups", {})
                if spec:
                    self._assign_filter_target(
                        "groups", spec, sample, [element_key], base_spec=False
                    )
                else:
                    resolved_spec["groups"] = {}

    def _build_element_filters_view(self) -> defaultdict[str, dict[str, dict]]:
        """Build compatibility element filter view from selected elements."""
        out = defaultdict(dict)

        for _, sample_elements in self.elements.items():
            for element_key, spec in sample_elements.get(
                self.element_type
            ).items():
                out[element_key] = {
                    "column": spec.get("column"),
                    "groups": spec.get("groups"),
                }
        return out
