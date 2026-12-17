"""Containers for normalized element/sample resolution requests."""

from collections import defaultdict
from collections.abc import Generator, Sequence, Sized
from typing import Any, Self
from uuid import UUID

from anndata import AnnData
from pydantic import BaseModel, Field, PrivateAttr, computed_field, model_validator

from sidus.logging.exceptions import SidusValueError
from sidus.tools._query._expr import Column
from sidus.tools._query._query import Query, QueryNormalizer
from sidus.tools._query.backends._anndata_store import get_query_keys
from sidus.tools.elements._elements import ElementRequest
from sidus.tools.elements._types import (
    ELEMENT_PROPERTY_REGISTRY,
    ConfigurationSource,
    DataElementType,
)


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
    sample_base: QueryNormalizer = Field(default_factory=QueryNormalizer)
    base_config: QueryNormalizer = Field(default_factory=QueryNormalizer)

    _attached_query_index: set[tuple[ConfigurationSource, UUID]] = PrivateAttr(
        default_factory=set
    )

    @computed_field
    @property
    def candidate_configs(self) -> list[QueryNormalizer]:
        """List of query configs from highest to lowest precedence."""
        return [self.sample.kwargs, self.sample_base, self.element.kwargs, self.base_config]

    @property
    def candidate_query_index(self) -> dict[tuple[ConfigurationSource, UUID], Query]:
        """Return a dictionary of query configs for the candidate."""
        resolved = self.get_query_config_with_source()
        if resolved is None:
            return {}
        query, idx = resolved
        return {(idx, query.source_token): query}

    @property
    def attached_query_index(self) -> set[tuple[ConfigurationSource, UUID]]:
        """Return the set of query tokens attached to a final element."""
        return self._attached_query_index

    @staticmethod
    def is_table_valid(query: Query, element_id: str | None, table: Any) -> bool:
        """Whether every column of ``query`` resolves against ``table``.

        Lives here rather than on the query so both parsers reach it where they
        test a query against a table source, and so the query itself stays free
        of storage knowledge. ``query`` is explicit because the annotation
        parser tests the subset of columns the element does not hold, not this
        candidate's whole query.

        Returns ``True`` for a non-AnnData element, which carries no columns to
        resolve against, so other annotated element types stay compatible.
        """
        if table is None or not isinstance(table, AnnData):
            return True
        return all(
            get_query_keys(column, table=table, element_id=element_id) is not None
            for column in query.walk_query(expr_type=Column)
        )

    def merged_config(self, element_type: DataElementType) -> dict[str, Any]:
        """Return the merged config for resolving an element of ``element_type``.

        Configuration precedence from highest to lowest is
        sample-element request, sample-base config, element-wise request, then
        global base config. Merge later dictionaries overriding earlier ones
        for the same keys and empty or ``None`` values are ignored. An element
        property that ``element_type`` does not own is dropped, so a setting from
        a shared level reaches only the elements that own it.
        """
        out = {}
        for c in self.candidate_configs[::-1]:
            if not c.base_config:
                continue
            update = {
                k: v
                for k, v in c.base_config.items()
                if v is not None and (not isinstance(v, Sized) or len(v) != 0)
            }
            out.update(update)
        return {
            k: v
            for k, v in out.items()
            if k not in ELEMENT_PROPERTY_REGISTRY
            or ELEMENT_PROPERTY_REGISTRY[k].applies_to(element_type)
        }

    def get_query_config_with_source(self) -> tuple[Query, ConfigurationSource] | None:
        """Return the effective query and the level that supplied it.

        Each level holds at most one query -- ``column`` and ``where`` are two
        spellings merged into a single plan -- so the highest-precedence level
        carrying one shadows the rest entirely.
        """
        effective_query = [
            (config.query, idx)
            for (idx, config) in zip(ConfigurationSource, self.candidate_configs, strict=True)
            if config.query
        ]
        return effective_query[0] if effective_query else None

    def mark_query_attached(self, idx: ConfigurationSource, query: Query) -> None:
        """Record that this candidate stored a query on a final element."""
        self._attached_query_index.add((idx, query.source_token))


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
            Values are normalized to :class:`~.QueryNormalizer` during
            initialization. These values store shared config for a sample and
            do not create requests for samples by themselves. Each
            ``sample_base`` key must also be present in ``sample`` or
            ``element`` requests.
        base_config: Global default configuration, normalized to
            :class:`~.QueryNormalizer` during initialization.
    """

    sample: list[ElementRequest] = Field(default_factory=list, frozen=True)
    element: list[ElementRequest] = Field(default_factory=list)
    #
    sample_base: dict[str | None, QueryNormalizer] = Field(default_factory=dict, frozen=True)
    base_config: QueryNormalizer = Field(default_factory=QueryNormalizer, frozen=True)
    #
    _samples_sampleids: set[str]
    _sample_defaults: dict[str | None, ElementRequest]
    _candidates: dict[str | None, list[ElementCandidate]]
    _candidate_query_index: dict[
        tuple[ConfigurationSource, UUID],
        tuple[tuple[DataElementType | None, str | None, str | None, str | None], Query],
    ]

    @model_validator(mode="after")
    def _validate_sample_base(self) -> Self:
        """Validate that all sample_base keys are inside the sample requests."""
        samples = self.sample + self.element
        #
        for sampleid in self.sample_base:
            if any(r.sampleid == sampleid for r in samples):
                continue
            sample_string = ", ".join(
                sorted(str(sid) for sid in {s.sampleid for s in self.sample})
            )
            element_string = ", ".join(
                sorted(str(eid) for eid in {e.sampleid for e in self.element})
            )
            raise SidusValueError(
                SAMPLE_MISMATCH_IN_SAMPLE_BASE, sampleid, sample_string, element_string
            )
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
            raise SidusValueError(SAMPLE_BASELINE_MISMATCH, *base)
        #
        generic_request.setdefault(None, ElementRequest())
        self._sample_defaults = generic_request
        return self

    @property
    def samples(self) -> tuple[str | None, ...]:
        """Return deterministic samples implied by sample/element requests.

        Per-sample base configs do not create requests for samples by themselves;
        they are validated during initialization and attached to candidates with
        matching sampleids after the respective sampleid candidates are identified.
        """
        samples = {
            *self._samples_sampleids,
            *(r.sampleid for r in self.element if r.sampleid is not None),
        }
        return tuple(sorted(samples)) if samples else (None,)

    @property
    def candidates(self) -> dict[str | None, list[ElementCandidate]]:
        """Return the current list of merged request candidates."""
        return self._candidates

    @property
    def candidate_query_index(
        self,
    ) -> dict[
        tuple[ConfigurationSource, UUID],
        tuple[tuple[DataElementType | None, str | None, str | None, str | None], Query],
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
        element_type: str | Sequence[str] | None,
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
        sample_base = self.sample_base.get(merged.sampleid, QueryNormalizer())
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

    def _find_matched_element_request(
        self, sampleid: str | None, sample: ElementRequest, elements: list[ElementRequest]
    ) -> ElementRequest | None:
        """Find a compatible element request by name, then element id.

        This allows users to specify element requests that apply to samples by name
        without needing to know element ids, while still supporting element id-based
        matching for cases where names are not unique. The match is merged with
        ``sample`` into one lookup request, so the the keys in the element request
        fill in any missing values in the sample request if they exist.
        """
        sets = [e for e in elements if self._elements_match(e, sample, 1)]
        if not sets:
            sets = [e for e in elements if self._elements_match(e, sample, 2)]
        if len(sets) > 1:
            raise SidusValueError(MULTIPLE_ELEMENT_MATCH, sampleid, sets)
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
            matches = self._find_matched_element_request(sampleid, sample, elements)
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
        element_type: str | Sequence[str] | None,
    ) -> None:
        """Add default per-type candidates missing from the candidate list.

        This ensures untyped or sample-default requests can still resolve one
        candidate per active element type when no explicit element request for
        that type was supplied.
        """
        element_type = DataElementType.parse(element_type, none_as_all=True)
        elements = [
            e
            for e in element_type
            if not any(c.request.element_type == e for c in self.candidates.get(sampleid, []))
        ]
        sample_defaults = self._sample_defaults.get(sampleid, self._sample_defaults[None])
        for etype in elements:
            element = ElementRequest(element_type=etype)
            merged = self.merge(sample_defaults, element, sampleid=sampleid)
            self._add_candidate(merged, sample_defaults, element)

    def _requests_for_sample(
        self,
        sampleid: str | None,
        element_type: str | Sequence[str] | None = None,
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
        self,
        element_type: str | Sequence[str] | None = None,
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


class ResolvedValidator:
    """A small class to encapsulate the valiation logic for resolved elements."""

    QUERIES_NO_ELEMENTS = "No elements were selected, but queries were requested: %s."
    NO_ELEMENTS = (
        "No elements were resolved for the requested element selector(s): %s. "
        "Please check the element selector(s) and try again."
    )
    MISSING_ELEMENTS = (
        "Could not find any matching elements for requested element "
        "selector(s): %s. The following requested selectors resolved "
        "to at least one element: %s."
    )
    MISSING_QUERIES = "Some queries for requested elements were not resolved: %s."
    MISSING_QUERY = (
        "The query for the added element could not be resolved to an element. "
        "Key: %r - query: %r."
    )

    def __init__(self, request_set: ElementRequestSet, resolved_keys: defaultdict) -> None:
        """Initialize the validator with a request set."""
        self.request_set = request_set
        self._resolved_keys = resolved_keys

    def _format_missing_queries(self, missing: Sequence) -> str:
        """Format a list of missing queries into a human-readable string."""
        return "; ".join(
            f"source input level:'{idx}' - source key:'{resolution_key!r}' "
            f"- query: '{queries}'."
            for (idx, _), (resolution_key, queries) in missing
        )

    def _validate_queries_no_elements(self) -> None:
        """Validate the condition where no elements were selected, but queries requested."""
        if any(self.request_set.candidate_query_index) and not any(
            self._resolved_keys.values()
        ):
            missing = self._format_missing_queries(
                self.request_set.candidate_query_index.items()
            )
            raise SidusValueError(self.QUERIES_NO_ELEMENTS, missing)

    def _iter_resolution_keys(
        self,
    ) -> Generator[tuple[DataElementType | None, str | None, str | None]]:
        """Iterate across samples."""
        for candidates in self.request_set.candidates.values():
            for candidate in candidates:
                if candidate.request.element_id is None:
                    continue
                element_type, element_id, _, name = candidate.request.resolution_key
                yield (element_type, element_id, name)

    def _validate_requested_elements(self) -> None:
        """Validate that explicit requested selectors resolved at least once."""
        resolved = {
            (element_type, element_id, name)
            for keys in self._resolved_keys.values()
            for element_type, element_id, _, name in keys
        }
        missing = tuple(
            dict.fromkeys(key for key in self._iter_resolution_keys() if key not in resolved)
        )
        if not missing:
            return
        if not resolved:
            raise SidusValueError(self.NO_ELEMENTS, missing)
        raise SidusValueError(self.MISSING_ELEMENTS, missing, resolved)

    def _iter_resolved_queries(
        self,
    ) -> Generator[tuple[ConfigurationSource, UUID], None, None]:
        """Iter over all resolved queries across samples."""
        for sample_candidates in self.request_set.candidates.values():
            for candidate in sample_candidates:
                yield from candidate.attached_query_index

    def _validate_queries(self) -> None:
        """Validate that attached field queries resolved to a final element.

        Raises:
            ValueError: If any requested column/where query did not attach to
                a resolved element.
        """
        resolved = set(self._iter_resolved_queries())
        requests = self.request_set.candidate_query_index
        missing = tuple(
            (query, data) for query, data in requests.items() if query not in resolved
        )
        if not missing:
            return
        raise SidusValueError(self.MISSING_QUERIES, self._format_missing_queries(missing))

    @classmethod
    def validate(cls, request_set: ElementRequestSet, resolved_keys: defaultdict) -> None:
        """Validate that all requested elements and queries resolved at least once."""
        validator = cls(request_set, resolved_keys)
        validator._validate_queries_no_elements()
        validator._validate_requested_elements()
        validator._validate_queries()

    def _missing_element_or_query(self, request: ElementRequest) -> None:
        """Validate that a single resolved request produced at least one element."""
        if not any(self._resolved_keys.values()):
            raise SidusValueError(self.NO_ELEMENTS, request.resolution_key)
        if not request.kwargs.query:
            return
        # if a query was added in the request, check that it resolved to an element
        requested = (ConfigurationSource.ELEMENT, request.kwargs.query.source_token)
        if not any(token == requested for token in self._iter_resolved_queries()):
            raise SidusValueError(self.MISSING_QUERY, request.resolution_key, requested)

    @classmethod
    def validate_requested_element(
        cls,
        request_set: ElementRequestSet,
        resolved_keys: defaultdict,
        new_request: ElementRequest,
    ) -> None:
        """Validate that a single resolved request produced at least one element."""
        validator = cls(request_set, resolved_keys)
        validator._missing_element_or_query(new_request)
