"""Helpers for interacting with :class:`~spatialdata.SpatialData`."""

from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from typing import Any, Self

from spatialdata import SpatialData

from sidus.logging.exceptions._base_exceptions import SidusValueError
from sidus.shared._docs import _docstring
from sidus.shared._types import ElementType
from sidus.tools.elements._elements import (
    DirectElementRequest,
    ElementObjectType,
    ElementRequest,
    SpatialContext,
)
from sidus.tools.elements._input_parsers import (
    build_element_requests,
    validate_element_properties,
)
from sidus.tools.elements._request_parsers import _AnnotationParser, _ElementParser
from sidus.tools.elements._request_set import (
    ElementRequestSet,
    ResolvedValidator,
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
        %{strict}s
        %{allow_extras}s

    %{sample_elements_support}s

    Examples:
        Use suffix matching with ``sampleid`` for one element type
        (also works across element types when ``element_type=None``).

        .. code-block:: python

            resolver = ElementResolver.from_inputs(
                data=sdata,
                sampleid="A",
                element_type="images",
                images="hires",
            )
            elements, context = resolver.resolve()
            [element.element_id for element in elements]
            # ['A_image_hires']

        Use mapping-based element-id input with per-element configs
        and multiple samples.

        .. code-block:: python

            resolver = ElementResolver.from_inputs(
                data=sdata,
                element_type="shapes",
                sampleid={
                    "A": {"elements": ["cells"]},
                    "B": {"elements": ["cells"]},
                },
                shapes={
                    "cells": {"bbox": (0, 10, 0, 10)},
                },
            )
            elements, context = resolver.resolve()
            [(element.name, element.element_id) for element in elements]
            # [('cells', 'A_shapes_cells'), ('cells', 'B_shapes_cells')]

    """

    def __init__(
        self,
        data: SpatialData | None = None,
        *,
        element_type: str | Sequence[str] | None = None,
        context: SpatialContext | None = None,
        request_set: ElementRequestSet | None = None,
        strict: bool = True,
        allow_extras: bool | Collection[str] = False,
    ) -> None:
        self.context = context or SpatialContext()
        self.element_type = DataElementType.parse(element_type)
        self.sdata: SpatialData = SpatialData() if data is None else data
        self.request_set = request_set or ElementRequestSet()
        self._strict = strict
        self._allow_extras = allow_extras
        self._resolved_keys: defaultdict[
            str | None,
            set[tuple[DataElementType | None, str | None, str | None, str | None]],
        ] = defaultdict(set)
        self._request_parser = _ElementParser(
            self.sdata, self.element_type, strict=self._strict
        )
        self._annotation_parser = _AnnotationParser(self.sdata)

    @_docstring.interpd
    @classmethod
    def from_inputs(
        cls,
        *args,
        element_type: str | Sequence[str] | None = None,
        strict: bool = True,
        allow_extras: bool | Collection[str] = False,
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
            %{where}s
            %{strict}s
            %{allow_extras}s
            **kwargs: Additional keyword arguments passed through to
                :func:`~.build_element_requests`.
        """
        sdata, normalized_request_set, context_request = build_element_requests(
            *args, element_type=element_type, allow_extras=allow_extras, **kwargs
        )
        return cls(
            data=sdata,
            context=context_request,
            element_type=element_type,
            request_set=normalized_request_set,
            strict=strict,
            allow_extras=allow_extras,
        )

    def add_request(self, request: ElementRequest | DirectElementRequest) -> Self:
        """Add one explicit request to this resolver.

        Add an element request to the resolver's request set. Requests are merged
        using sample-element, sample-base, element-wise, then global precedence.
        Use :func:`~.element_request` to create an element request. The requests
        added here should be typed by an element type already, if the resolver
        does not have a specific element type, the type will be added.

        Args:
            request: The element request to add.

        Raises:
            SidusValueError: If the request's element type is not given and
                the resolver's element type is not given or is not a single
                element type.
            ValueError: If the request's configuration contains unsupported
                element properties (see ``allow_extras``).
        """
        direct = request if isinstance(request, DirectElementRequest) else None
        request = request if direct is None else direct.request
        validate_element_properties(request, allow_extras=self._allow_extras)
        if direct is not None:
            direct.register(self.sdata, coordinate_system=self.context.coordinate_system)
        if request.element_type is None and (
            self.element_type is None or len(self.element_type) > 1
        ):
            msg = (
                "Cannot add request with element type '%s' to resolver with "
                "element type '%s'. Please specify a single element type for "
                "the resolver or use a request with no element type."
            )
            raise SidusValueError(msg, (request.element_type, self.element_type))
        #
        if not DataElementType.is_type(request.element_type, self.element_type):
            self.element_type.append(self.element_type)
        #
        self.request_set.element.append(request)
        return self

    def _reset_resolved_state(self) -> None:
        """Set the resolved state for this round of resolution."""
        self._resolved_keys = defaultdict(set)
        self.request_set.requests_across_samples(self.element_type)
        self._request_parser = _ElementParser(
            self.sdata, self.element_type, strict=self._strict
        )
        self._annotation_parser = _AnnotationParser(self.sdata)

    def _resolve_candidates(
        self, *, request: ElementRequest | None = None
    ) -> list[ElementObjectType]:
        """Resolve candidate requests for all samples."""
        elements = []
        for sampleid, candidate in self.request_set.iter_candidates():
            if request is not None and candidate.element is not request:
                continue
            parsed_elements = [
                self._annotation_parser.parse_annotations(element, candidate)
                for element in self._request_parser.parse_candidate(candidate)
            ]
            if parsed_elements:
                self._resolved_keys[sampleid].add(candidate.request.resolution_key)
            elements.extend(parsed_elements)
        return elements

    def resolve(self) -> tuple[list[ElementObjectType], SpatialContext]:
        """Resolve element selections for all samples."""
        self._reset_resolved_state()
        elements = self._resolve_candidates()
        ResolvedValidator.validate(self.request_set, self._resolved_keys)
        return elements, SpatialContext.from_resolved_elements(
            self.sdata, elements, self.context
        )

    def resolve_request(
        self, request: ElementRequest | DirectElementRequest
    ) -> tuple[list[ElementObjectType], SpatialContext]:
        """Resolve a single element request into typed elements.

        Args:
            request: The element request to resolve.

        Returns:
            A tuple of the resolved :class:`~.ElementObjectType` instances
            and the final :class:`~.SpatialContext`.
        """
        self.add_request(request)
        new_request = self.request_set.element[-1]
        self._reset_resolved_state()
        elements = self._resolve_candidates(request=new_request)
        ResolvedValidator.validate_requested_element(
            self.request_set, self._resolved_keys, new_request
        )
        return elements, SpatialContext.from_resolved_elements(
            self.sdata, elements, self.context
        )


@_docstring.interpd
def _elements_from_requests(
    data: SpatialData,
    element_type: str | Sequence[str] | None = None,
    context: SpatialContext | None = None,
    request_set: ElementRequestSet | None = None,
    *,
    strict: bool = True,
) -> tuple[SpatialData, list[ElementObjectType], SpatialContext]:
    """Resolve a pre-built request set into typed elements and context.

    Args:
        data: A :class:`~spatialdata.SpatialData` instance containing elements.
        element_type: Element type or element types to resolve. When provided,
            restrict selection to those element types. If ``None``, all
            element types are resolved.
        context: Optional spatial context for resolution defaults.
        request_set: A :class:`~.ElementRequestSet` containing normalized
            element selection requests to resolve.
        %{strict}s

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
    element_type: str | Sequence[str] | None = None,
    strict: bool = True,
    allow_extras: bool | Collection[str] = False,
    **kwargs,
) -> tuple[SpatialData, list[ElementObjectType], SpatialContext]:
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
        %{where}s
        %{strict}s
        %{allow_extras}s
        **kwargs: Additional configuration applied to the selected elements,
            restricted to the supported element properties (``scale``, ``channels``,
            etc.) and query keys, unless ``allow_extras`` permits additional names.

    Returns:
        The normalized :class:`~spatialdata.SpatialData`, resolved element
        configs, and final :class:`~.SpatialContext`.

    %{sample_elements_support}s
    """
    sdata, requests, context = build_element_requests(
        data, sampleid, element_type=element_type, allow_extras=allow_extras, **kwargs
    )
    #
    return _elements_from_requests(sdata, element_type, context, requests, strict=strict)
