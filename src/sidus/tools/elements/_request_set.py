"""Containers for normalized element/sample resolution requests."""

from collections import defaultdict
from collections.abc import Generator, Sequence
from typing import Any, Self
from uuid import UUID

from pydantic import BaseModel, Field, PrivateAttr
from pydantic.fields import computed_field
from pydantic.functional_validators import model_validator

from sidus.shared.utils._utils import _merge_dicts
from sidus.tools.elements._elements import ElementRequest
from sidus.tools.elements._query_config import QueryConfigNormalizer, QueryConfigSet
from sidus.tools.elements._types import ConfigurationSource, DataElementType


class ElementCandidate(BaseModel):
    """Merged request ready for element-key lookup for one sample.

    Candidate configuration precedence from highest to lowest is
    sample-element request, sample-base config, element-wise request, then
    global base config.

    Args:
        request: Merged request used for concrete element lookup.
        sample: Original sample request or sample default that
            contributed to the merge, if any.
        element: Original element request that contributed to the merge,
            if any.
        sample_base: Per-sample base configuration for the candidate's
            :term:`sampleid`. This config is attached to candidates for a
            sample; it is not a standalone request source.
        base_config: Global default configuration.
    """

    request: ElementRequest
    sample: ElementRequest = Field(default_factory=ElementRequest)
    element: ElementRequest = Field(default_factory=ElementRequest)
    sample_base: QueryConfigNormalizer = Field(default_factory=QueryConfigNormalizer)
    base_config: QueryConfigNormalizer = Field(default_factory=QueryConfigNormalizer)

    _attached_query_index: set[tuple[ConfigurationSource, str, UUID]] = PrivateAttr(
        default_factory=set
    )

    @classmethod
    def from_inputs(
        cls,
        element_type: DataElementType | str | None = None,
        element_id: str | None = None,
        sampleid: str | None = None,
        name: str | None = None,
        **kwargs,
    ) -> Self:
        """Create an explicit request from resolver-style keyword inputs.

        Args:
            element_type: Optional element type hint used for lookup
                disambiguation.
            element_id: Optional element selector or concrete key.
            sampleid: Optional sample id. Nested sample mappings are not
                accepted by this direct constructor.
            name: Optional logical request alias.
            **kwargs: Additional element configuration to normalize.

        Returns:
            A normalized candidate.
        """
        request = ElementRequest(
            element_type=element_type,
            element_id=element_id,
            sampleid=sampleid,
            name=name,
            kwargs=kwargs,
        )
        return cls(request=request, sample=request)

    @computed_field
    @property
    def candidate_configs(self) -> list[QueryConfigNormalizer]:
        """List of query configs from highest to lowest precedence."""
        return [self.sample.kwargs, self.sample_base, self.element.kwargs, self.base_config]

    @computed_field
    @property
    def merged_config(self) -> dict[str, Any]:
        """Return a merged config for element resolution.

        Configuration precedence from highest to lowest is
        sample-element request, sample-base config, element-wise request, then
        global base config. In :func:`~._merge_dicts`, later dictionaries
        override earlier ones for the same keys and empty or ``None``
        values are ignored.
        """
        return _merge_dicts(*[c.base_config for c in self.candidate_configs[::-1]])

    @property
    def candidate_query_index(
        self,
    ) -> dict[tuple[ConfigurationSource, str, UUID], QueryConfigSet]:
        """Return a dictionary of query configs for the candidate."""
        out = {}
        for name in QueryConfigNormalizer.FILTER_FIELDS:
            if idx_queries := self.get_query_config_with_source(name):
                queries, idx = idx_queries
                for query in queries:
                    out[(idx, name, query.source_token)] = query
        return out

    @property
    def attached_query_index(self) -> set[tuple[ConfigurationSource, str, UUID]]:
        """Return the set of query tokens attached to a final element."""
        return self._attached_query_index

    def get_query_config_with_source(
        self, name: str
    ) -> tuple[list[QueryConfigSet], ConfigurationSource] | None:
        """Return the effective enum, query config pair for column or groups."""
        effective_queries = [
            (getattr(q, name), ConfigurationSource(i))
            for (i, q) in enumerate(self.candidate_configs)
            if getattr(q, name)
        ]
        return effective_queries[0] if effective_queries else None

    def mark_query_attached(
        self, idx: ConfigurationSource, name: str, query: QueryConfigSet
    ) -> None:
        """Record that this candidate stored a query on a final element."""
        self._attached_query_index.add((idx, name, query.source_token))


SAMPLE_MISMATCH_IN_SAMPLE_BASE = (
    "Sample-level configuration found for '%s', but is not specified in "
    "either the 'sample' or 'element' requests. This indicates a malformed "
    "request state. The 'sample' key in the configuration must also "
    "correspond to a requested sample. Selected samples were: %s, and samples "
    "selected by elements were: '%s'."
)
SAMPLE_BASELINE_MISMATCH = (
    "Multiple sample requests found for sampleid '%s': %s. This indicates a "
    "malformed request state. Each sampleid should only be specified once "
    "without any additional configuration. Please combine requests or "
    "ensure that unique configurations have unique name aliases assigned."
)
MULTIPLE_ELEMENT_MATCH = (
    "Multiple element names match onto the same samples %s: %s. Resolution "
    "order is ambiguous. Please combine requests or ensure that unique "
    "configurations have unique name aliases assigned."
)


class ElementRequestSet(BaseModel):
    """Container for normalized sample and element resolution requests.

    Candidate configuration precedence from highest to lowest is
    sample-element request, sample-base config, element-wise request, then
    global base config.

    Args:
        sample: Top-level sample requests. Named sample requests can
            merge with element requests by name or element ID.
        element: Element level requests which can include a sample id
            to bind the request to a specific sample. Element requests can
            merge with named sample requests by name or element ID.
        sample_base: Per-sample base configuration keyed by sample ID.
            Values are normalized to :class:`~.QueryConfigNormalizer` during
            initialization. These values store shared config for a sample and
            do not create requests for samples by themselves. Each
            ``sample_base`` key must also be present in ``sample`` or
            ``element`` requests.
        base_config: Global default configuration, normalized to
            :class:`~.QueryConfigNormalizer` during initialization.
    """

    sample: list[ElementRequest] = Field(default_factory=list, frozen=True)
    element: list[ElementRequest] = Field(default_factory=list)
    #
    sample_base: dict[str | None, QueryConfigNormalizer] = Field(default_factory=dict, frozen=True)
    base_config: QueryConfigNormalizer = Field(default_factory=QueryConfigNormalizer, frozen=True)
    #
    _samples_sampleids: set[str]
    _sample_defaults: dict[str | None, ElementRequest]
    _candidates: dict[str | None, list[ElementCandidate]]
    _attached_query_index: dict[
        tuple[ConfigurationSource, str, UUID],
        tuple[
            tuple[DataElementType | None, str | None, str | None, str | None],
            QueryConfigSet,
        ],
    ]

    @model_validator(mode="after")
    def _validate_sample_base(self) -> Self:
        """Validate that all sample_base keys are inside the sample requests."""
        samples = self.sample + self.element
        #
        for sampleid in self.sample_base:
            if any(r.sampleid == sampleid for r in samples):
                continue
            sample_string = ", ".join(sorted({s.sampleid for s in self.sample}))
            element_string = ", ".join(sorted({e.sampleid for e in self.element}))
            base = (sampleid, sample_string, element_string)
            raise ValueError(SAMPLE_MISMATCH_IN_SAMPLE_BASE % base)
        #
        self._samples_sampleids = {r.sampleid for r in self.sample if r.sampleid is not None}
        self._candidates = defaultdict(list)
        self._candidate_query_index = {}
        return self

    @model_validator(mode="after")
    def _validate_sample_defaults(self) -> Self:
        """Validate that sample defaults are unique per sampleid."""
        generic_request: dict[str, ElementRequest] = {}
        for sample in self.sample:
            if sample.name is not None or sample.element_id is not None:
                continue
            #
            if sample.sampleid not in generic_request:
                generic_request[sample.sampleid] = sample
                continue
            #
            base = (sample.sampleid, [generic_request[sample.sampleid], sample])
            raise ValueError(SAMPLE_BASELINE_MISMATCH % base)
        #
        generic_request.setdefault(None, ElementRequest())
        self._sample_defaults = generic_request
        return self

    @computed_field
    @property
    def samples(self) -> tuple[str | None]:
        """Return deterministic samples implied by sample/element requests.

        Per-sample base configs do not create requests for samples by
        themselves; they are validated during initialization and attached
        to candidates with matching sampleids after the respective
        sampleid candidates are identified.
        """
        samples = self._samples_sampleids
        samples.update({r.sampleid for r in self.element if r.sampleid is not None})
        if not samples:
            return (None,)
        return tuple(sorted(samples))

    @computed_field
    @property
    def candidates(self) -> dict[str | None, list[ElementCandidate]]:
        """Return the current list of merged request candidates."""
        return self._candidates

    @property
    def candidate_query_index(
        self,
    ) -> dict[
        tuple[ConfigurationSource, str, UUID],
        tuple[
            tuple[DataElementType | None, str | None, str | None, str | None],
            QueryConfigSet,
        ],
    ]:
        """Return the current dictionary of query configs for all candidates."""
        return self._candidate_query_index

    @staticmethod
    def _elements_match(element: ElementRequest, sample: ElementRequest, stage: int) -> bool:
        """Return whether an element request can merge with a sample request.

        Args:
            element: Request defined at the element level.
            sample: Named sample request.
            stage: Match stage. Stage ``1`` compares request ``name`` values;
                stage ``2`` compares ``element_id`` values.
        """
        field_name = "name" if stage == 1 else "element_id"
        return (DataElementType.is_type(element.element_type, sample.element_type)) and (
            getattr(element, field_name) == getattr(sample, field_name)
        )

    @staticmethod
    def merge(
        left: ElementRequest,
        right: ElementRequest | None,
        *,
        name: str | None = None,
        sampleid: str | None = None,
    ) -> ElementRequest:
        """Merge two requests into one lookup request.

        ``right`` values precedence for final request parameters. The optional
        ``sampleid`` argument represents the current sample ID andcis used when
        neither request has a sample ID.
        """
        right = ElementRequest() if right is None else right
        #
        return ElementRequest(
            name=name or right.name or left.name,
            element_id=right.element_id or left.element_id,
            element_type=right.element_type or left.element_type,
            sampleid=right.sampleid or left.sampleid or sampleid,
            direct=right.direct or left.direct,
        )

    def _get_element_requests(
        self,
        sampleid: str | None,
        element_type: DataElementType | str | Sequence[DataElementType | str] | None,
    ) -> list[ElementRequest]:
        """Return element requests that apply to one sample and type filter."""
        return [
            element
            for element in self.element
            if DataElementType.is_type(element.element_type, element_type, none_as_all=False)
            and (element.sampleid is None or element.sampleid == sampleid)
        ]

    def _add_candidate(
        self, merged: ElementRequest, sample: ElementRequest, element: ElementRequest
    ) -> None:
        """Add a candidate for a merged element/sample request."""
        sample_base = self.sample_base.get(merged.sampleid, QueryConfigNormalizer())
        candidate = ElementCandidate(
            request=merged,
            sample=sample,
            element=element,
            sample_base=sample_base,
            base_config=self.base_config,
        )
        self._candidates[merged.sampleid].append(candidate)
        for token, _id in candidate.candidate_query_index.items():
            self._candidate_query_index.setdefault(token, (merged.resolution_key, _id))

    def _find_matching_element_request(
        self, sampleid: str | None, sample: ElementRequest, elements: list[ElementRequest]
    ) -> ElementRequest | None:
        """Find a compatible element request by name, then element id.

        This allows users to specify element requests that apply to samples by
        name without needing to know element ids, while still supporting
        element id-based matching for cases where names are not unique.
        """
        sets = [e for e in elements if self._elements_match(e, sample, 1)]
        #
        if not sets:
            sets = [e for e in elements if self._elements_match(e, sample, 2)]
        #
        if len(sets) > 1:
            raise ValueError(MULTIPLE_ELEMENT_MATCH % (sampleid, sets))
        #
        base = sets[0] if sets else ElementRequest()
        merged = self.merge(base, sample, sampleid=sampleid)
        self._add_candidate(merged, sample, base)
        return sets[0] if sets else None

    def _find_matched_requests(
        self, sampleid: str | None, elements: list[ElementRequest]
    ) -> set[tuple[str | None, DataElementType | None]]:
        """Find and merge element requests that match named sample requests."""
        matched = set()
        for sample in self.sample:
            if (sample.sampleid is not None and sample.sampleid != sampleid) or (
                sample.name is sample.element_id is None
            ):
                continue
            matches = self._find_matching_element_request(sampleid, sample, elements)
            if matches:
                matched.add((matches.name, matches.element_type))
        return matched

    def _find_element_candidates(
        self,
        sampleid: str | None,
        elements: list[ElementRequest],
        matches: set[tuple[str | None, DataElementType | None]],
    ) -> None:
        """Return a candidate for an unmerged element request."""
        remaining = [e for e in elements if (e.name, e.element_type) not in matches]
        sample_defaults = self._sample_defaults.get(sampleid, self._sample_defaults[None])
        #
        for element in remaining:
            merged = self.merge(element, sample_defaults, sampleid=sampleid)
            self._add_candidate(merged, sample_defaults, element)

    def _with_missing_type_defaults(
        self,
        sampleid: str | None,
        element_type: DataElementType | str | Sequence[DataElementType | str] | None,
    ) -> None:
        """Add default per-type candidates missing from the candidate list.

        This ensures untyped or sample-default requests can still resolve one
        candidate per active element type when no explicit element request for
        that type was supplied.
        """
        element_type = DataElementType.parse(element_type, none_as_all=True)
        #
        elements = [
            e
            for e in element_type
            if not any(c.request.element_type == e for c in self.candidates.get(sampleid, []))
        ]
        sample_defaults = self._sample_defaults.get(sampleid, self._sample_defaults[None])
        #
        for etype in elements:
            element = ElementRequest(element_type=etype)
            merged = self.merge(sample_defaults, element, sampleid=sampleid)
            self._add_candidate(merged, sample_defaults, element)

    def _requests_for_sample(
        self,
        sampleid: str | None,
        element_type: DataElementType | str | Sequence[DataElementType | str] | None = None,
    ) -> None:
        """Get merged request candidates for one sample.

        Candidate construction proceeds in three stages:
            - named sample requests merge with compatible element requests
              on 'name' or 'element_id'.
            - remaining unmerged element requests specified by the given
              ``element_type`` or types are added
            - defaults are added for any input ``element_types`` that still
              have no candidate.

        .. warning::
            The resolution expects that ``element`` requests are already
            typed by the ``element_type`` field. Untyped element requests
            are ignored because the requests violate the API contract and
            were likely constructed outside of the set tools.
        """
        elements = self._get_element_requests(sampleid, element_type)
        # First merge sample requests with matching element requests by name
        # or element id.
        matched = self._find_matched_requests(sampleid, elements)
        # Then add remaining element requests that haven't been merged.
        self._find_element_candidates(sampleid, elements, matched)
        # Finally, add default candidates for any missing element types.
        if sampleid is None or sampleid in self._sample_defaults:
            self._with_missing_type_defaults(sampleid, element_type)

    def requests_across_samples(
        self, element_type: DataElementType | str | Sequence[DataElementType | str] | None = None
    ) -> None:
        """Get merged request candidates for all samples.

        Args:
            element_type: Optional element type or types to filter the
                returned candidates. If ``None``, all candidates are returned.
        """
        self._candidates = defaultdict(list)
        self._candidate_query_index = {}
        for sampleid in self.samples:
            self._requests_for_sample(sampleid, element_type)

    def iter_candidates(self) -> Generator[tuple[str | None, ElementCandidate]]:
        """Iterate over all candidates across samples."""
        for sampleid, candidates in self.candidates.items():
            yield from ((sampleid, candidate) for candidate in candidates)

    def iter_resolution_keys(
        self,
    ) -> Generator[
        tuple[
            str | None,
            tuple[tuple[DataElementType | None, str | None, str | None, str | None], ...],
        ]
    ]:
        """Iterate over all candidates across samples."""
        for sampleid, candidates in self.candidates.items():
            yield (
                sampleid,
                tuple(
                    dict.fromkeys(
                        candidate.request.resolution_key
                        for candidate in candidates
                        if candidate.request.element_id is not None
                    )
                ),
            )


class ResolvedValidator:
    """A small class to encapsulate the valiation logic for resolved elements."""

    def __init__(self, request_set: ElementRequestSet, resolved_keys: defaultdict) -> None:
        """Initialize the validator with a request set."""
        self.request_set = request_set
        self._resolved_keys = resolved_keys

    def _validate_requested_elements(
        self,
        sampleid: str | None,
        requested: (
            Sequence[tuple[DataElementType | None, str | None, str | None, str | None]] | None
        ),
    ) -> None:
        """Validate that explicit requested selectors resolved at least once."""
        #
        missing = tuple(key for key in requested if key not in self._resolved_keys[sampleid])
        if not missing:
            return
        msg = (
            "Could not find any matching elements for requested element "
            f"selectors: {missing}. The following requested selectors resolved "
            f"to at least one element: {self._resolved_keys[sampleid]}."
        )
        raise ValueError(msg)

    def validate_requested_elements(self) -> None:
        """Validate that explicit requested selectors resolved at least once."""
        for sampleid, requested in self.request_set.iter_resolution_keys():
            self._validate_requested_elements(sampleid, requested)

    def validate_queries(self) -> tuple:
        """Return attached field queries across candidates in resolution order.

        Returns:
            A set correspnding to the keys in ``candidate_query_index`` dictionary
            for the queries that were attached and resolved to an element.
        """
        resolved_queries = {
            token
            for sample_candidates in self.request_set.candidates.values()
            for candidate in sample_candidates
            for token in candidate.attached_query_index
        }
        #
        missing = tuple(
            (query, data)
            for query, data in self.request_set.candidate_query_index.items()
            if query not in resolved_queries
        )
        #
        if not missing:
            return
        #
        details = "; ".join(
            f"level {idx} - {name} query keys {queries} for resolution of request "
            f"{resolution_key!r}"
            for (idx, name, _), (resolution_key, queries) in missing
        )
        msg = f"Could not attach effective element query configurations: {details}."
        raise ValueError(msg)

    @classmethod
    def validate(cls, request_set: ElementRequestSet, resolved_keys: defaultdict) -> None:
        """Validate that all requested elements and queries resolved at least once."""
        cls(request_set, resolved_keys).validate_requested_elements()
        cls(request_set, resolved_keys).validate_queries()
