"""Helpers for interacting with :class:`~spatialdata.SpatialData`."""

from collections.abc import Iterable, Mapping
from typing import Any, Self

from anndata import AnnData
from dask import dataframe as dd
from geopandas import GeoDataFrame
from spatialdata import SpatialData
from spatialdata.models import get_table_keys
from xarray import DataArray, DataTree

from sidus.shared._docs import _docstring
from sidus.shared.utils._utils import _as_list
from sidus.tools.elements._elements import (
    BaseElement,
    DataElementType,
    ElementRequest,
    ShapesElement,
    SpatialContext,
)
from sidus.tools.elements._input_parsers import (
    ElementRequestNormalizer,
    _ElementInputParser,
)
from sidus.tools.elements._request_parsers import (
    _ElementParser,
    _ElementSelector,
    _validate_table_name_consistency,
)
from sidus.tools.elements._request_set import (
    ElementRequestSet,
    ResolvedCandidate,
)
from sidus.tools.elements._target_config import (
    TargetConfig,
    TargetConfigNormalizer,
)


@_docstring.interpd
def build_element_requests(
    data: SpatialData | None,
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
        %(data_args)s
        %(sampleid_args)s
        %(element_type_args)s
        %(images_args)s
        %(labels_args)s
        %(shapes_args)s
        %(points_args)s
        %(tables_args)s
        %(coordinate_system_args)s
        %(bbox_args)s
        %(column_args)s
        %(groups_args)s
        strict: If `False`, return all elements of `element_type` when
            neither `sampleid` nor an element identifier is provided.
    """
    context_request = SpatialContext(
        bbox=bbox, coordinate_system=coordinate_system
    )
    if isinstance(element_type, str):
        element_type = DataElementType(element_type)
    #
    sdata, element_ids = _ElementInputParser().parse_input_data(
        data, images, labels, shapes, points, tables, context_request
    )
    #
    normalizer = ElementRequestNormalizer(sdata, element_type, context_request)
    request_set = normalizer.normalize_inputs(sampleid, element_ids, **kwargs)
    #
    return normalizer.sdata, request_set, context_request


@_docstring.interpd
class ElementResolver:
    """Select SpatialData elements by sample and element-specific constraints.

    This class provides methods for building element resolvers from high-level
    raw input grammar and for resolving selected elements to typed element
    objects.

    Args:
        data: A :class:`~spatialdata.SpatialData` object to resolve elements
            from.
        elements: A list of :class:`~.BaseElement` objects to resolve for
            annotation-aligned filtering.
        context: A :class:`~.SpatialContext` defining global selection filters
            to apply across all samples and element types.
        request_set: A :class:`~.ElementRequestSet` containing
            normalized element selection requests to resolve. Requests
            are merged with later scopes taking precedence over earlier
            ones in the case of overlap.
        strict: If ``False``, return all elements of ``element_type`` when
            neither ``sampleid`` nor an element identifier is provided.

    %(sample_elements_support)s

    Examples:
        Use suffix matching with ``sampleid`` for one element type
        (also works across element types when ``element_type=None``).

        >>> handler = ElementResolver.from_inputs(
        ...     data=sdata,
        ...     sampleid="sampleA",
        ...     element_type="images",
        ...     images="hires",
        ... )
        >>> handler.elements
        ["sampleA_image_hires"]

        Use mapping-based element-id input with per-element configs
        and multiple samples.

        >>> handler = ElementResolver.from_inputs(
        ...     data=sdata,
        ...     element_type="shapes",
        ...     sampleid={
        ...         "A": {"elements": ["hires"]},
        ...         "B": {"elements": ["hires"]},
        ...     },
        ...     shapes={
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
        data: SpatialData | None = None,
        *,
        element_type: DataElementType | str | None = None,
        context: SpatialContext | None = None,
        request_set: ElementRequestSet | None = None,
        strict: bool = True,
    ):
        self.context = context or SpatialContext()
        if element_type is not None and isinstance(element_type, str):
            element_type = DataElementType(element_type)
        self.element_type = element_type
        self.sdata: SpatialData = data or SpatialData()
        self.request_set = (
            request_set.copy()
            if request_set is not None
            else ElementRequestSet()
        )
        self._selector = _ElementSelector(
            self.sdata, element_type, strict=strict
        )
        #
        self.elements: list[BaseElement] = []
        self._requested_element_ids: set[str] = set()
        self._resolved_requested_element_ids: set[str] = set()

    @_docstring.interpd
    @classmethod
    def from_inputs(
        cls,
        *args,
        element_type: DataElementType | str | None = None,
        strict: bool = True,
        request_set: ElementRequestSet | None = None,
        **kwargs,
    ):
        """Build a resolver from high-level raw input grammar.

        Args:
            %(data_args)s
            %(sampleid_args)s
            %(element_type_args)s
            %(images_args)s
            %(labels_args)s
            %(shapes_args)s
            %(points_args)s
            %(tables_args)s
            %(coordinate_system_args)s
            %(bbox_args)s
            %(column_args)s
            %(groups_args)s
            strict: If ``False``, return all elements of ``element_type`` when
                neither ``sampleid`` nor an element identifier is provided.
            request_set: A :class:`~.ElementRequestSet` containing
                normalized element selection requests to resolve. Requests
                provided here are merged with any requests derived from raw
                inputs to the class method. See the note in the class
                documenation for details on how requests are merged.
            **kwargs: Additional keyword arguments passed through to
                :func:`~.build_element_requests`.
        """
        sdata, normalized_request_set, context_request = build_element_requests(
            *args, element_type=element_type, **kwargs
        )
        if request_set is not None:
            normalized_request_set.extend(request_set)
        return cls(
            data=sdata,
            context=context_request,
            element_type=element_type,
            request_set=normalized_request_set,
            strict=strict,
        )

    def _build_element_parser(self) -> _ElementParser:
        """Build parser from the current request set state."""
        return _ElementParser(
            self.sdata,
            context=self.context,
            base_config=self.request_set.base_config,
            samples_config=self.request_set.sample_base,
        )

    def add_request(
        self,
        *,
        element_type: DataElementType | str | None = None,
        element_id: str | None = None,
        sampleid: str | None = None,
        name: str | None = None,
        request: ElementRequest | None = None,
        kwargs: Mapping[str, Any] | None = None,
    ) -> Self:
        """Add one explicit request to this resolver."""
        request = ElementRequest.from_inputs(
            element_type=element_type,
            element_id=element_id,
            sampleid=sampleid,
            name=name,
            request=request,
            kwargs=kwargs,
        )
        self.request_set.element_requests.append(request)
        return self

    def add_requests(
        self,
        requests: ElementRequestSet | Iterable[ElementRequest],
    ) -> Self:
        """Add a normalized request set or explicit request collection."""
        if isinstance(requests, ElementRequestSet):
            self.request_set.extend(requests)
            return self
        if isinstance(requests, Mapping):
            raise TypeError(
                "`add_requests` accepts ElementRequestSet or explicit "
                "ElementRequest iterables; use `from_inputs` for mappings."
            )

        for request in requests:
            self.add_request(request=request)
        return self

    def _reset_resolution_state(self) -> None:
        """Reset resolver output and request-tracking state."""
        self.elements = []
        self._requested_element_ids = set()
        self._resolved_requested_element_ids = set()

    def _resolve_candidate(
        self,
        parser: _ElementParser,
        sampleid: str | None,
        candidate: ResolvedCandidate,
    ) -> list[BaseElement]:
        """Resolve one merged request candidate to typed elements."""
        request = candidate.request
        if request.element_id is not None:
            self._requested_element_ids.add(
                (request.element_id, request.element_type)
            )

        matched_element_ids = self._selector.safe_lookup_element(
            request.element_type, request.element_id, request.sampleid
        )
        out = []
        for eid in matched_element_ids:
            parsed = parser.parse_resolved_requests(
                eid,
                sampleid,
                request,
                candidate.element_request,
                candidate.sample_request,
            )
            if parsed is not None:
                out.append(parsed)
        if out:
            self._resolved_requested_element_ids.add(
                (request.element_id, request.element_type)
            )
        return out

    def _validate_requested_elements(self) -> None:
        """Validate that explicit requested selectors resolved at least once."""
        requested_elements = self._requested_element_ids
        if requested_elements.issubset(self._resolved_requested_element_ids):
            return
        missing = requested_elements - self._resolved_requested_element_ids
        raise ValueError(
            "Could not find any matching elements for requested element "
            "selectors: "
            f"{missing}. The following requested selectors resolved to "
            "at least one element: "
            f"{self._resolved_requested_element_ids}."
        )

    def resolve(self):
        """Resolve element selections for all samples.

        Validate coordinate-system consistency during resolution.
        """
        self._reset_resolution_state()
        parser = self._build_element_parser()
        for sampleid in self.request_set.sample_scopes():
            request_candidates = self.request_set.requests_for_sample(
                sampleid, self.element_type
            )

            for candidate in request_candidates:
                self.elements.extend(
                    self._resolve_candidate(parser, sampleid, candidate)
                )
        self._validate_requested_elements()
        return self.elements


@_docstring.interpd
class AnnotatedResolver:
    """Resolve annotated shapes/points selections and table-derived filters.

    Args:
        data: A :class:`~spatialdata.SpatialData` object.
        elements: A list of :class:`~.BaseElement` objects to resolve for
            annotation-aligned filtering.
        %(element_type_args)s
        %(set_table_annotation_target_args)s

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
        data: SpatialData,
        elements: list[BaseElement],
        element_type: DataElementType | None = DataElementType.SHAPES,
        *,
        set_table_annotation_target: bool = False,
    ):
        if isinstance(element_type, str):
            element_type = DataElementType(element_type)
        element_type = (
            (DataElementType.SHAPES) if element_type is None else element_type
        )
        self.element_type = _as_list(element_type)

        self._set_table_annotation_target = set_table_annotation_target
        self.sdata = data
        self.elements = elements

        #
        self._shape_target_normalizer = TargetConfigNormalizer()

    @property
    def elements_by_sample(self) -> dict[str, list[ShapesElement]]:
        """Mapping from sample ID to list of selected elements for that sample.

        Only includes elements of the type(s) this resolver is configured for.
        """
        elements_with_type = [
            e for e in self.elements if e.element_type in self.element_type
        ]
        samples = {e.sampleid for e in elements_with_type}
        return {
            sample: [e for e in elements_with_type if e.sampleid == sample]
            for sample in samples
        }

    def _get_candidate_annotation_targets(
        self,
        tables_elements: list[BaseElement],
        candidate_elements: list[BaseElement],
    ) -> tuple[list, list]:
        """Collect candidate annotation targets from selected tables.

        Candidates are grouped by stronger region-key matches and fallback
        instance-key matches.
        """
        region_keys = []
        instance_keys = []

        for c_element in tables_elements:
            table = self.sdata[c_element.element_id]
            regions, region_key, instance_key = get_table_keys(table)

            instance_matches = []
            for element in candidate_elements:
                element_data = self.sdata[element.element_id]
                if isinstance(element_data, dd.DataFrame):
                    element_index_names = [element_data.index.name]
                else:
                    element_index_names = element_data.index.names
                if (
                    instance_key in element_data.columns
                    or instance_key in element_index_names
                ):
                    instance_matches.append(element.element_id)

            if len(instance_matches) == 0:
                continue

            element_matches = [
                e_key for e_key in instance_matches if e_key in regions
            ]

            if len(element_matches) == 1:
                region_keys.append(
                    (
                        c_element.element_id,
                        element_matches[0],
                        region_key,
                        instance_key,
                    )
                )
                continue

            if len(element_matches) > 1:
                raise ValueError(
                    f"Table {c_element.element_id!r} maps to multiple selected "
                    f"elements via regions: {element_matches}."
                )

            if len(instance_matches) == 1:
                instance_keys.append(
                    (
                        c_element.element_id,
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
        region_key: str | None,
        instance_key: str | None,
    ):
        """Set table annotation metadata when enabled."""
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
        target_kwargs: dict[str, TargetConfig],
        sampleid: str | None,
        candidate_elements: list[BaseElement],
    ) -> tuple[str, str]:
        """Resolve table and target element for table-derived filter keys.

        Resolution priority:
            1. Prefer explicit region key matches in tables
            2. Fall back to instance-key matches only if no explicit region key
               matches are found for any candidate tables.
        """
        table_name = _validate_table_name_consistency(target_kwargs)
        #
        tables_elements = ElementResolver.from_inputs(
            data=self.sdata,
            element_type=DataElementType.TABLES,
            sampleid=sampleid,
            table_name=table_name,
            column=target_kwargs,
            strict=True,
        ).resolve()
        #
        if len(tables_elements) == 0:
            raise ValueError(
                f"No tables found matching sampleid {sampleid}, "
                f"table_name={table_name}, "
                f"columns={list(target_kwargs.keys())}."
            )

        region_keys, instance_keys = self._get_candidate_annotation_targets(
            tables_elements, candidate_elements
        )

        candidates = region_keys if len(region_keys) > 0 else instance_keys

        if len(candidates) == 0:
            raise ValueError(
                f"Could not resolve a unique table/shape target for sampleid "
                f"{sampleid}, table_name={table_name}, "
                f"columns={list(target_kwargs.keys())}. "
                f"No valid region-key or instance-key matches were found."
            )

        if len(candidates) > 1:
            match_type = (
                "region-key" if len(region_keys) > 0 else "instance-key"
            )
            raise ValueError(
                f"Multiple {match_type} matches found for sampleid "
                f"{sampleid}, table_name={table_name}, "
                f"columns={list(target_kwargs.keys())}. "
                f"Matches: {[(c[0], c[1]) for c in candidates]}."
            )
        #
        out_table_name, element_key, region_key, instance_key = candidates[0]
        self._set_annotation_target(
            out_table_name, element_key, region_key, instance_key
        )
        return out_table_name, element_key

    def _resolve_direct_element_matches(
        self, keys: list[str], candidate_elements: list[BaseElement]
    ) -> list[str]:
        """Find selected elements that directly contain all requested keys."""
        matched = []
        key_set = set(keys)
        for element in candidate_elements:
            element_data = self.sdata[element.element_id]
            element_columns = set(element_data.columns)
            if isinstance(element_data, dd.DataFrame):
                element_index_names = [element_data.index.name]
            else:
                element_index_names = element_data.index.names
            element_idx_names = {
                x for x in element_index_names if x is not None
            }
            if key_set.issubset(element_columns | element_idx_names):
                matched.append(element.element_id)
        return matched

    def _set_target(
        self, target_name, config, name, *, base_filters: bool = True
    ):
        target_config = [
            element
            for element in self.elements
            if element.element_id == target_name
        ]
        if len(target_config) == 0:
            raise ValueError(
                f"Cannot set filter target {name}={config} for element "
                f"{target_name!r} because it is not among the selected "
                f"elements: {[e.element_id for e in self.elements]}."
            )
        if len(target_config) > 1:
            raise ValueError(
                f"Multiple selected elements have the same element_id "
                f"{target_name!r}, cannot set filter target {name}={config}."
            )
        target_config = target_config[0]
        #
        old_config = getattr(target_config, name)
        if old_config is not None and len(old_config) > 0 and base_filters:
            return
        setattr(target_config, name, config)

    def _assign_filter_target(
        self,
        val_name: str,
        config: dict[str, TargetConfig] | TargetConfig,
        sampleid: str | None,
        candidate_elements: list[BaseElement],
        *,
        base_filters: bool = True,
    ):
        """Assign one normalized filter specification to resolved targets."""
        direct_matches = self._resolve_direct_element_matches(
            list(config.keys()), candidate_elements
        )
        if direct_matches:
            for element_id in direct_matches:
                self._set_target(
                    element_id, config, val_name, base_filters=base_filters
                )
            return

        table_name, annotation_target = self._get_annotation_target_from_tables(
            config, sampleid, candidate_elements
        )
        for v in config.values():
            v.table_name = table_name
        self._set_target(
            annotation_target, config, val_name, base_filters=base_filters
        )

    def _parse_filter_input(
        self,
        column: (
            str | list[str] | Mapping[str, Any] | list[Mapping[str, Any]] | None
        ) = None,
        groups: (
            str | list[str] | Mapping[str, Any] | list[Mapping[str, Any]] | None
        ) = None,
    ):
        """Normalize ``column`` / ``groups`` and dispatch filter assignments."""
        column_configs = self._shape_target_normalizer.normalize(
            column, "column"
        )
        group_configs = self._shape_target_normalizer.normalize(
            groups, "groups"
        )
        #
        for config in column_configs.values():
            for sampleid, elements in self.elements_by_sample.items():
                self._assign_filter_target("column", config, sampleid, elements)

        for config in group_configs.values():
            for sampleid, elements in self.elements_by_sample.items():
                self._assign_filter_target("groups", config, sampleid, elements)

    def _parse_prelabeled_filters(self) -> None:
        """Apply resolved mapping configs to selected elements."""
        for sampleid, elements in self.elements_by_sample.items():
            for element in elements:
                #
                if element.column:
                    column = self._shape_target_normalizer.flatten(
                        element.column, "column"
                    )
                    self._assign_filter_target(
                        "column",
                        column,
                        sampleid,
                        [element],
                        base_filters=False,
                    )
                #
                if element.groups:
                    groups = self._shape_target_normalizer.flatten(
                        element.groups, "groups"
                    )
                    self._assign_filter_target(
                        "groups",
                        groups,
                        sampleid,
                        [element],
                        base_filters=False,
                    )

    def _enforce_element_filter_defaults(self) -> None:
        """Ensure selected elements have default filter mappings."""
        for elements in self.elements_by_sample.values():
            for element in elements:
                if not element.column:
                    self._set_target(
                        element.element_id, {}, "column", base_filters=False
                    )
                if not element.groups:
                    self._set_target(
                        element.element_id, {}, "groups", base_filters=False
                    )

    def resolve(
        self,
        column: (
            str | list[str] | Mapping[str, Any] | list[Mapping[str, Any]] | None
        ) = None,
        groups: (
            str | list[str] | Mapping[str, Any] | list[Mapping[str, Any]] | None
        ) = None,
    ) -> list[BaseElement]:
        """Resolve annotation-aligned elements.

        Assign table-derived filter targets.

        Args:
            column: Column name(s) to use as annotation filter targets. Can be a
                single column name, a list of column names, or a mapping from
                sample ID to column name(s). Column names must be present in at
                least one selected shapes/points element or in a compatible
                annotating table for resolution to succeed.
            groups: Group name(s) to use as annotation filter targets. Can be a
                single group name, a list of group names, or a mapping from
                sample ID to group name(s). Group names must be present in at
                least one selected shapes/points element or in a compatible
                annotating table for resolution to succeed.
        """
        self._parse_prelabeled_filters()
        self._parse_filter_input(column, groups)
        self._enforce_element_filter_defaults()
        return self.elements


def resolve_annotated_elements(
    resolver: ElementResolver, *, resolve_annotations: bool = True
) -> list[BaseElement]:
    """Resolve annotated elements from a resolver instance."""
    if not resolver.elements:
        _ = resolver.resolve()
    #
    if not resolve_annotations or (
        resolver.element_type
        not in {DataElementType.SHAPES, DataElementType.POINTS}
        and resolver.element_type is not None
    ):
        resolved_context = SpatialContext.from_resolved_elements(
            resolver.sdata, resolver.elements, resolver.context
        )
        return resolver.elements, resolved_context
    #
    annotated_resolver = AnnotatedResolver(
        resolver.sdata, resolver.elements, resolver.element_type
    )
    base_config = resolver.request_set.base_config
    #
    elements = annotated_resolver.resolve(
        column=base_config.get("column"),
        groups=base_config.get("groups"),
    )
    resolved_context = SpatialContext.from_resolved_elements(
        resolver.sdata, elements, resolver.context
    )
    return elements, resolved_context


def resolve_element_requests(
    data: SpatialData,
    request_set: ElementRequestSet,
    element_type: DataElementType | str | None = None,
    context: SpatialContext | None = None,
    *,
    strict: bool = True,
    resolve_annotations: bool = True,
) -> tuple[SpatialData, list[BaseElement], SpatialContext]:
    """Resolve a pre-built request set into typed elements and context.

    Args:
        data: A :class:`~spatialdata.SpatialData` instance containing elements.
        request_set: An :class:`~.ElementRequestSet` containing normalized
            element selection requests.
        element_type: One of ``"images"``, ``"labels"``, ``"shapes"``,
            ``"points"``, or ``"tables"``. When provided, restrict selection
            to that element type. If ``None``, all element types are resolved.
        context: Optional spatial context for resolution defaults.
        strict: If ``False``, return all elements of ``element_type`` when
            neither ``sampleid`` nor an element identifier is provided.
        resolve_annotations: Whether to resolve annotation-derived filters for
            shapes/points selections.
    """
    resolver = ElementResolver(
        data=data,
        element_type=element_type,
        context=context,
        request_set=request_set,
        strict=strict,
    )
    #
    elements, resolved_context = resolve_annotated_elements(
        resolver, resolve_annotations=resolve_annotations
    )
    return resolver.sdata, elements, resolved_context


@_docstring.interpd
def resolve_elements(
    data: SpatialData | None,
    sampleid: (
        str | Mapping[str, Any] | list[str | Mapping[str, Any]] | None
    ) = None,
    *,
    element_type: DataElementType | str | None = None,
    strict: bool = True,
    resolve_annotations: bool = True,
    **kwargs,
) -> tuple[SpatialData, list[BaseElement], SpatialContext]:
    """Convenience function to resolve elements.

    Wraps :class:`~.ElementResolver` and :class:`~.AnnotatedResolver`
    to resolve elements in one step.

    Args:
        %(data_args)s
        %(sampleid_args)s
        %(element_type_args)s
        %(images_args)s
        %(labels_args)s
        %(shapes_args)s
        %(points_args)s
        %(tables_args)s
        %(coordinate_system_args)s
        %(bbox_args)s
        %(column_args)s
        %(groups_args)s
        strict: If ``False``, return all elements of ``element_type`` when
            neither ``sampleid`` nor an element identifier is provided.
        resolve_annotations: Whether to resolve annotation-derived filters for
            shapes/points selections.
        **kwargs: Additional resolver keyword arguments.


    %(sample_elements_support)s
    """
    sdata, requests, context = build_element_requests(
        data, sampleid, element_type=element_type, **kwargs
    )
    #
    return resolve_element_requests(
        sdata,
        requests,
        element_type,
        context,
        strict=strict,
        resolve_annotations=resolve_annotations,
    )
