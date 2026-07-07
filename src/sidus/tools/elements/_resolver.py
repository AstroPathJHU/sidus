"""Helpers for interacting with :class:`~spatialdata.SpatialData`."""

from collections.abc import Mapping
from typing import Any, Self

import dask.dataframe as dd
from anndata import AnnData
from geopandas import GeoDataFrame
from spatialdata import SpatialData
from spatialdata.models import get_table_keys
from xarray import DataArray, DataTree

from sidus.shared._docs import _docstring
from sidus.tools.elements._elements import (
    BaseElement,
    DataElementType,
    ElementRequest,
    SpatialContext,
)
from sidus.tools.elements._input_parsers import (
    ElementRequestNormalizer,
    _ElementInputParser,
)
from sidus.tools.elements._query_config import (
    QueryConfig,
    QueryConfigNormalizer,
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

    Returns:
        The normalized :class:`~spatialdata.SpatialData`, unresolved
        :class:`~.ElementRequestSet`, and requested :class:`~.SpatialContext`.
    """
    context_request = SpatialContext(
        bbox=bbox, coordinate_system=coordinate_system
    )
    element_type = DataElementType.normalize_to_list(element_type)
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
        element_type: Optional element type or types to resolve. If ``None``,
            all element types are considered.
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
        >>> elements = handler.resolve()
        >>> [element.element_id for element in elements]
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
        >>> elements = handler.resolve()
        >>> [(element.name, element.element_id) for element in elements]
        [("cells", "A_shapes_cells"), ("cells", "B_shapes_cells")]

    """

    def __init__(
        self,
        data: SpatialData | None = None,
        *,
        element_type: DataElementType | str | None = None,
        context: SpatialContext | None = None,
        request_set: ElementRequestSet | None = None,
        strict: bool = True,
    ) -> None:
        self.context = context or SpatialContext()
        self.element_type = DataElementType.normalize_to_list(element_type)
        self.sdata: SpatialData = SpatialData() if data is None else data
        self.request_set = request_set or ElementRequestSet()
        self._selector = _ElementSelector(
            self.sdata, self.element_type, strict=strict
        )
        #
        self.elements: list[BaseElement] = []
        self._requested_element_ids: set[tuple[str, DataElementType | None]] = (
            set()
        )
        self._resolved_requested_element_ids: set[
            tuple[str, DataElementType | None]
        ] = set()

    @_docstring.interpd
    @classmethod
    def from_inputs(
        cls,
        *args,
        element_type: DataElementType | str | None = None,
        strict: bool = True,
        **kwargs,
    ) -> Self:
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
            **kwargs: Additional keyword arguments passed through to
                :func:`~.build_element_requests`.
        """
        sdata, normalized_request_set, context_request = build_element_requests(
            *args, element_type=element_type, **kwargs
        )
        return cls(
            data=sdata,
            context=context_request,
            element_type=element_type,
            request_set=normalized_request_set,
            strict=strict,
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
        self.request_set.element.append(request)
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
                eid, sampleid, request, candidate.element, candidate.sample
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
            f"selectors: {missing}. The following requested selectors resolved "
            f"to at least one element: {self._resolved_requested_element_ids}."
        )

    def resolve(self) -> list[BaseElement]:
        """Resolve element selections for all samples.

        Validate coordinate-system consistency during resolution.
        """
        self._reset_resolution_state()
        parser = _ElementParser(
            self.sdata, request_set=self.request_set, context=self.context
        )
        #
        for sampleid in self.request_set.samples:
            #
            request_candidates = self.request_set.requests_for_sample(
                sampleid, self.element_type
            )
            #
            for candidate in request_candidates:
                self.elements.extend(
                    self._resolve_candidate(parser, sampleid, candidate)
                )
            #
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
    ) -> None:
        element_type = (
            (DataElementType.SHAPES) if element_type is None else element_type
        )
        self.element_type = DataElementType.normalize_to_list(element_type)
        #
        self._set_table_annotation_target = set_table_annotation_target
        self.sdata = data
        self.elements = elements

    @property
    def elements_by_sample(self) -> dict[str | None, list[BaseElement]]:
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
            cid = c_element.element_id
            table = self.sdata[cid]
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
                    (cid, element_matches[0], region_key, instance_key)
                )
                continue

            if len(element_matches) > 1:
                raise ValueError(
                    f"Table {cid!r} maps to multiple selected "
                    f"elements via regions: {element_matches}."
                )

            if len(instance_matches) == 1:
                instance_keys.append(
                    (cid, instance_matches[0], region_key, instance_key)
                )
        return region_keys, instance_keys

    def _set_annotation_target(
        self,
        table_name: str,
        element_key: str,
        region_key: str | None,
        instance_key: str | None,
    ) -> None:
        """Set table annotation metadata when enabled."""
        if self._set_table_annotation_target:
            table = self.sdata[table_name]
            regions, _, _ = get_table_keys(table)
            if element_key not in regions:
                self.sdata.set_table_annotates_spatialelement(
                    table_name, element_key, region_key, instance_key
                )

    def _get_annotation_target_from_tables(
        self,
        target_kwargs: Mapping[str, QueryConfig],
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
        self,
        target_name: str,
        config: Mapping[str, QueryConfig],
        name: str,
        candidates: list[BaseElement],
        *,
        is_base: bool = True,
    ) -> None:
        """Set filter config on matching target elements.

        Base/global filters apply to every selected config with the matching
        element ID that does not already have the target field populated.
        Pre-labeled element filters apply only to the alias/config that carried
        the original filter request.
        """
        if is_base:
            target_config = [
                element
                for element in self.elements
                if element.element_id == target_name
            ]
        else:
            target_config = [
                element
                for element in self.elements
                if element.element_id == target_name
                and element.name == candidates[0].name
            ]
        #
        if len(target_config) == 0:
            raise ValueError(
                f"Cannot set filter target {name}={config} for element "
                f"{target_name!r} because it is not among the selected "
                f"elements: {[e.element_id for e in self.elements]}."
            )
        #
        if is_base:
            target_config = [
                element
                for element in target_config
                if getattr(element, name) is None
                or len(getattr(element, name)) == 0
            ]
        #
        if not target_config:
            return
        #
        for target in target_config:
            setattr(target, name, config)

    def _assign_filter_target(
        self,
        val_name: str,
        config: Mapping[str, QueryConfig],
        sampleid: str | None,
        candidate_elements: BaseElement | list[BaseElement],
        *,
        is_base: bool = True,
    ) -> None:
        """Assign one normalized filter specification to resolved targets."""
        candidates = (
            [candidate_elements]
            if not isinstance(candidate_elements, list)
            else candidate_elements
        )
        direct_matches = self._resolve_direct_element_matches(
            list(config.keys()), candidates
        )
        if direct_matches:
            for element_id in direct_matches:
                self._set_target(
                    element_id, config, val_name, candidates, is_base=is_base
                )
            return

        table_name, annotation_target = self._get_annotation_target_from_tables(
            config, sampleid, candidates
        )
        for v in config.values():
            v.table_name = table_name
        self._set_target(
            annotation_target, config, val_name, candidates, is_base=is_base
        )

    def _parse_prelabeled_filters(self) -> None:
        """Apply resolved mapping configs to selected elements."""
        for sampleid, elements in self.elements_by_sample.items():
            for element in elements:
                for name, config in element.iter_fields(["column", "groups"]):
                    self._assign_filter_target(
                        name, config, sampleid, element, is_base=False
                    )

    def _parse_filter_input(self, query_config: QueryConfigNormalizer) -> None:
        """Normalize ``column`` / ``groups`` and dispatch filter assignments."""
        for config in query_config.column.values():
            for sampleid, elements in self.elements_by_sample.items():
                self._assign_filter_target(
                    "column", config.queries, sampleid, elements
                )
        for config in query_config.groups.values():
            for sampleid, elements in self.elements_by_sample.items():
                self._assign_filter_target(
                    "groups", config.queries, sampleid, elements
                )

    def resolve(self, query_config: QueryConfigNormalizer) -> list[BaseElement]:
        """Resolve annotation-aligned elements.

        Assign table-derived filter targets.

        Args:
            query_config: A :class:`~.QueryConfigNormalizer` containing
                normalized ``column`` and ``groups`` filter specifications.
        """
        self._parse_prelabeled_filters()
        self._parse_filter_input(query_config)
        return self.elements


def resolve_annotated_elements(
    resolver: ElementResolver, *, resolve_annotations: bool = True
) -> tuple[list[BaseElement], SpatialContext]:
    """Resolve annotated elements and the resulting spatial context.

    Args:
        resolver: Resolver containing the normalized request set and
            :class:`~spatialdata.SpatialData` container.
        resolve_annotations: If ``False``, skip annotation-derived filter
            assignment and return the element resolver output directly.

    Returns:
        The resolved element configs and final :class:`~.SpatialContext`.
    """
    if not resolver.elements:
        _ = resolver.resolve()
    #
    if not resolve_annotations or (
        resolver.element_type is not None
        and all(
            element_type not in {DataElementType.SHAPES, DataElementType.POINTS}
            for element_type in resolver.element_type
        )
    ):
        resolved_context = SpatialContext.from_resolved_elements(
            resolver.sdata, resolver.elements, resolver.context
        )
        return resolver.elements, resolved_context
    #
    annotated_resolver = AnnotatedResolver(
        resolver.sdata, resolver.elements, resolver.element_type
    )
    #
    elements = annotated_resolver.resolve(
        query_config=resolver.request_set.base_config
    )
    resolved_context = SpatialContext.from_resolved_elements(
        resolver.sdata, elements, resolver.context
    )
    return elements, resolved_context


def resolve_element_requests(
    data: SpatialData,
    element_type: DataElementType | str | None = None,
    context: SpatialContext | None = None,
    request_set: ElementRequestSet | None = None,
    *,
    strict: bool = True,
) -> tuple[SpatialData, list[BaseElement], SpatialContext]:
    """Resolve a pre-built request set into typed elements and context.

    Args:
        data: A :class:`~spatialdata.SpatialData` instance containing elements.
        element_type: One of ``"images"``, ``"labels"``, ``"shapes"``,
            ``"points"``, or ``"tables"``. When provided, restrict selection
            to that element type. If ``None``, all element types are resolved.
        context: Optional spatial context for resolution defaults.
        request_set: A :class:`~.ElementRequestSet` containing normalized
            element selection requests to resolve.
        strict: If ``False``, return all elements of ``element_type`` when
            neither ``sampleid`` nor an element identifier is provided.

    Returns:
        The input :class:`~spatialdata.SpatialData`, resolved element configs,
        and final :class:`~.SpatialContext`.
    """
    resolver = ElementResolver(
        data=data,
        element_type=element_type,
        context=context,
        request_set=request_set,
        strict=strict,
    )
    #
    elements, resolved_context = resolve_annotated_elements(resolver)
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
        **kwargs: Additional keyword arguments passed through as properties to
            the selected elements (BBox, Scale, Channels, etc.).

    Returns:
        The normalized :class:`~spatialdata.SpatialData`, resolved element
        configs, and final :class:`~.SpatialContext`.

    %(sample_elements_support)s
    """
    sdata, requests, context = build_element_requests(
        data, sampleid, element_type=element_type, **kwargs
    )
    #
    return resolve_element_requests(
        sdata, element_type, context, requests, strict=strict
    )
