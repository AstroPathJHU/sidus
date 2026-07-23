"""Helpers for interacting with :class:`~spatialdata.SpatialData`."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any, Self

from spatialdata import SpatialData

from sidus.shared._docs import _docstring
from sidus.shared._types import ElementType
from sidus.tools.elements._elements import (
    ElementRequest,
    ImagesElement,
    LabelsElement,
    PointsElement,
    ShapesElement,
    SpatialContext,
    TablesElement,
)
from sidus.tools.elements._input_parsers import build_element_requests
from sidus.tools.elements._query_config import QueryConfigSet
from sidus.tools.elements._request_parsers import _parse_request_from_candidate
from sidus.tools.elements._request_set import (
    ElementCandidate,
    ElementRequestSet,
)
from sidus.tools.elements._types import DataElementType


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
            are merged using sample-element, sample-base, element-wise, then
            global precedence.
        strict: If ``False``, return all elements of ``element_type`` when
            neither ``sampleid`` nor an element identifier is provided.

    %{sample_elements_support)s

    Examples:
        Use suffix matching with ``sampleid`` for one element type
        (also works across element types when ``element_type=None``).

        >>> resolver = ElementResolver.from_inputs(
        ...     data=sdata,
        ...     sampleid="sampleA",
        ...     element_type="images",
        ...     images="hires",
        ... )
        >>> elements, context = resolver.resolve()
        >>> [element.element_id for element in elements]
        ["sampleA_image_hires"]

        Use mapping-based element-id input with per-element configs
        and multiple samples.

        >>> resolver = ElementResolver.from_inputs(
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
        >>> elements, context = resolver.resolve()
        >>> [(element.name, element.element_id) for element in elements]
        [("cells", "A_shapes_cells"), ("cells", "B_shapes_cells")]

    """

    def __init__(
        self,
        data: SpatialData | None = None,
        *,
        element_type: (
            DataElementType | str | Sequence[DataElementType | str] | None
        ) = None,
        context: SpatialContext | None = None,
        request_set: ElementRequestSet | None = None,
        strict: bool = True,
    ) -> None:
        self.context = context or SpatialContext()
        self.element_type = DataElementType.parse(element_type)
        self.sdata: SpatialData = SpatialData() if data is None else data
        self.request_set = request_set or ElementRequestSet()
        self._strict = strict
        self._resolved_keys: defaultdict[
            str | None,
            set[tuple[DataElementType | None, str | None, str | None, str | None]],
        ] = defaultdict(set)

    @_docstring.interpd
    @classmethod
    def from_inputs(
        cls,
        *args,
        element_type: (
            DataElementType | str | Sequence[DataElementType | str] | None
        ) = None,
        strict: bool = True,
        **kwargs,
    ) -> Self:
        """Build a resolver from high-level raw input grammar.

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

    def add_request(self, request: ElementRequest) -> Self:
        """Add one explicit request to this resolver.

        See :func:`~.element_request` for supported grammar and arguments.
        Briefly, requests can be specified by sampleid, element type, and
        element identifier, with optional additional element-specific
        configuration. Requests passed here must indicate their
        intended element type, either by the ``element_type`` argument, by
        including the element type in the request, or by passing a direct
        element.

        Args:
            request: The element request to add.
        """
        self.request_set.element.append(request)
        #
        return self

    def _resolve_candidate(
        self, sampleid: str | None, c: ElementCandidate
    ) -> list[
        ImagesElement | LabelsElement | ShapesElement | PointsElement | TablesElement
    ]:
        """Resolve one request to typed elements."""
        parsed_elements = _parse_request_from_candidate(
            self.sdata, c, self.context, self.element_type, strict=self._strict
        )
        if parsed_elements:
            self._resolved_keys[sampleid].add(c.request.resolution_key)
        return parsed_elements

    def _validate_requested_elements(
        self,
        sampleid: str | None,
        requested: (
            Sequence[tuple[DataElementType | None, str | None, str | None, str | None]]
            | None
        ),
    ) -> None:
        """Validate that explicit requested selectors resolved at least once."""
        #
        missing = tuple(
            key for key in requested if key not in self._resolved_keys[sampleid]
        )
        if not missing:
            return
        msg = (
            "Could not find any matching elements for requested element "
            f"selectors: {missing}. The following requested selectors resolved "
            f"to at least one element: {self._resolved_keys[sampleid]}."
        )
        raise ValueError(msg)

    def _validate_query_attachments(self) -> None:
        """Validate that each effective query source reached a final element."""
        sources: dict[
            object,
            tuple[str, str | None, ElementCandidate, QueryConfigSet, bool],
        ] = {}
        for sampleid, candidate in self.request_set.iter_candidates():
            for field in ("column", "groups"):
                for query in candidate.get_query_config(field):
                    attached = candidate.is_query_attached(query)
                    source = sources.get(query.source_token)
                    if source is None:
                        sources[query.source_token] = (
                            field,
                            sampleid,
                            candidate,
                            query,
                            attached,
                        )
                    elif attached and not source[-1]:
                        sources[query.source_token] = (*source[:-1], True)
        missing = [source for source in sources.values() if not source[-1]]
        if not missing:
            return
        details = "; ".join(
            f"{field} query {query.as_string()} for sample {sampleid!r}, "
            f"request {candidate.request.resolution_key!r}"
            for field, sampleid, candidate, query, _ in missing
        )
        msg = f"Could not attach effective element query configurations: {details}."
        raise ValueError(msg)

    def resolve(
        self,
    ) -> tuple[
        list[
            ImagesElement | LabelsElement | ShapesElement | PointsElement | TablesElement
        ],
        SpatialContext,
    ]:
        """Resolve element selections for all samples.

        Validate coordinate-system consistency during resolution.
        """
        self._resolved_keys = defaultdict(set)
        #
        self.request_set.requests_across_samples(self.element_type)
        #
        elements = []
        for sampleid, candidate in self.request_set.iter_candidates():
            elements.extend(self._resolve_candidate(sampleid, candidate))
        #
        for sampleid, candidates in self.request_set.iter_resolution_keys():
            self._validate_requested_elements(sampleid, candidates)
        #
        self._validate_query_attachments()
        #
        resolved_context = SpatialContext.from_resolved_elements(
            self.sdata, elements, self.context
        )
        #
        return elements, resolved_context


def _elements_from_requests(
    data: SpatialData,
    element_type: DataElementType | str | Sequence[DataElementType | str] | None = None,
    context: SpatialContext | None = None,
    request_set: ElementRequestSet | None = None,
    *,
    strict: bool = True,
) -> tuple[
    SpatialData,
    list[ImagesElement | LabelsElement | ShapesElement | PointsElement | TablesElement],
    SpatialContext,
]:
    """Resolve a pre-built request set into typed elements and context.

    Args:
        data: A :class:`~spatialdata.SpatialData` instance containing elements.
        element_type: Element type or element types to resolve. When provided,
            restrict selection to those element types. If ``None``, all
            element types are resolved.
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
    elements, resolved_context = resolver.resolve()
    #
    return resolver.sdata, elements, resolved_context


@_docstring.interpd
def resolve_elements(
    data: SpatialData | ElementType | None,
    sampleid: str | Mapping[str, Any] | list[str | Mapping[str, Any]] | None = None,
    *,
    element_type: DataElementType | str | Sequence[DataElementType | str] | None = None,
    strict: bool = True,
    **kwargs,
) -> tuple[
    SpatialData,
    list[ImagesElement | LabelsElement | ShapesElement | PointsElement | TablesElement],
    SpatialContext,
]:
    """Function to resolve elements in a :class:`~spatialdata.SpatialData`.

    Wraps :func:`~.build_element_requests` and
    :func:`~._elements_from_requests` to provide a single interface for
    resolving elements from raw user input grammar.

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
        strict: If ``False``, return all elements of ``element_type`` when
            neither ``sampleid`` nor an element identifier is provided.
        **kwargs: Additional keyword arguments passed through as properties to
            the selected elements (BBox, Scale, Channels, etc.).

    Returns:
        The normalized :class:`~spatialdata.SpatialData`, resolved element
        configs, and final :class:`~.SpatialContext`.

    %{sample_elements_support)s
    """
    sdata, requests, context = build_element_requests(
        data, sampleid, element_type=element_type, **kwargs
    )
    #
    return _elements_from_requests(sdata, element_type, context, requests, strict=strict)
