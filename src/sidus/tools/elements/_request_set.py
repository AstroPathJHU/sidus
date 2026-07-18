"""Containers for normalized element/sample resolution requests."""

from collections import defaultdict
from collections.abc import Generator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Self

from sidus.shared.utils._utils import _merge_dicts
from sidus.tools.elements._elements import DataElementType, ElementRequest
from sidus.tools.elements._query_config import (
    QueryConfigNormalizer,
    QueryConfigSet,
)


@dataclass(frozen=True)
class ElementCandidate:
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
    sample: ElementRequest = field(default_factory=ElementRequest)
    element: ElementRequest = field(default_factory=ElementRequest)
    sample_base: QueryConfigNormalizer = field(
        default_factory=QueryConfigNormalizer
    )
    base_config: QueryConfigNormalizer = field(
        default_factory=QueryConfigNormalizer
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
        return cls(request, request)

    @property
    def candidate_configs(self) -> list[QueryConfigNormalizer]:
        """List of query configs from highest to lowest precedence."""
        return [
            self.sample.kwargs,
            self.sample_base,
            self.element.kwargs,
            self.base_config,
        ]

    @property
    def merged_config(self) -> dict[str, Any]:
        """Return a merged config for element resolution.

        Configuration precedence from highest to lowest is
        sample-element request, sample-base config, element-wise request, then
        global base config. In :func:`~._merge_dicts`, later dictionaries
        override earlier ones for the same keys and empty or ``None``
        values are ignored.
        """
        return _merge_dicts(
            *[c.base_config for c in self.candidate_configs[::-1]]
        )

    def get_query_config(self, name: str) -> list[QueryConfigSet]:
        """Return the candidates query config.

        The highest precedence query config is returned from the candidate's
        sample, sample_base, element, and base configs. If no query config
        matches the element ID and table, an empty list is returned.

        Args:
            name: Query config attribute to resolve, either ``"column"`` or
                ``"groups"``.
        """
        queries_list = [
            getattr(q, name) for q in self.candidate_configs if getattr(q, name)
        ]
        return queries_list[0] if queries_list else []


@dataclass(init=False)
class ElementRequestSet:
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

    _sample: list[ElementRequest] = field(default_factory=list)
    element: list[ElementRequest] = field(default_factory=list)
    _sample_base: dict[
        str | None, Mapping[str, Any] | QueryConfigNormalizer
    ] = field(default_factory=dict)
    _base_config: dict[str, Any] | QueryConfigNormalizer = field(
        default_factory=QueryConfigNormalizer
    )
    _samples_sampleids: set[str] = field(default_factory=set, init=False)
    _sample_defaults: dict[str | None, ElementRequest] = field(
        default_factory=dict, init=False
    )
    _candidates: dict[str | None, list[ElementCandidate]] = field(
        default_factory=defaultdict(list), init=False
    )

    def __init__(
        self,
        sample: list[ElementRequest] | None = None,
        element: list[ElementRequest] | None = None,
        sample_base: (
            dict[str | None, Mapping[str, Any] | QueryConfigNormalizer] | None
        ) = None,
        base_config: dict[str, Any] | QueryConfigNormalizer | None = None,
    ) -> None:
        """Normalize base config and sample base to QueryConfigNormalizer."""
        self._base_config = QueryConfigNormalizer.normalize(base_config or {})
        #
        self._sample_base = {}
        for sampleid, config in (sample_base or {}).items():
            self._sample_base[sampleid] = QueryConfigNormalizer.normalize(
                config
            )
        #
        self._sample = [ElementRequest()] if sample is None else sample
        self.element = [ElementRequest()] if element is None else element
        self._samples_sampleids = {
            r.sampleid for r in self._sample if r.sampleid is not None
        }
        # validate that all sample_base keys are inside the sample requests
        self._validate_sample_base()
        self._sample_defaults = self._validate_sample_defaults()
        self._candidates = defaultdict(list)

    @property
    def sample(self) -> tuple[ElementRequest]:
        """The sample requests."""
        return tuple(self._sample)

    @property
    def sample_base(self) -> dict[str | None, QueryConfigNormalizer]:
        """The per-sample base configuration mapping."""
        return self._sample_base

    @property
    def base_config(self) -> QueryConfigNormalizer:
        """The global base configuration."""
        return self._base_config

    @property
    def samples(self) -> tuple[str | None]:
        """Return deterministic samples implied by sample/element requests.

        Per-sample base configs do not create requests for samples by
        themselves; they are validated during initialization and attached
        to candidates with matching sampleids after the respective
        sampleid candidates are identified.
        """
        samples = self._samples_sampleids
        samples.update(
            {r.sampleid for r in self.element if r.sampleid is not None}
        )
        if not samples:
            return (None,)
        return tuple(sorted(samples))

    @property
    def candidates(self) -> dict[str | None, list[ElementCandidate]]:
        """Return the current list of merged request candidates."""
        return self._candidates

    @staticmethod
    def _elements_match(
        element: ElementRequest, sample: ElementRequest, stage: int
    ) -> bool:
        """Return whether an element request can merge with a sample request.

        Args:
            element: Request defined at the element level.
            sample: Named sample request.
            stage: Match stage. Stage ``1`` compares request ``name`` values;
                stage ``2`` compares ``element_id`` values.
        """
        field_name = "name" if stage == 1 else "element_id"
        return (
            DataElementType.is_type(element.element_type, sample.element_type)
        ) and (getattr(element, field_name) == getattr(sample, field_name))

    @staticmethod
    def merge(
        left: ElementRequest,
        right: ElementRequest | None,
        *,
        name: str | None = None,
        sampleid: str | None = None,
    ) -> ElementRequest:
        """Merge two requests into one lookup request.

        ``right`` values precedence for final request parameters.
        The optional ``sampleid`` argument represents the current sample ID and
        is used when neither request has a sample ID.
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

    def _validate_sample_base(self) -> None:
        """Validate that all sample_base keys are inside the sample requests."""
        for sampleid in self.sample_base:
            if not any(
                r.sampleid == sampleid for r in self._sample + self.element
            ):
                msg = (
                    f"Sample-level configuration for {sampleid!r} is not "
                    "present in either the 'sample' or 'element' requests. "
                    "The 'sample' key in the configuration must also "
                    "correspond to a requested sample."
                )
                raise ValueError(msg)

    def _validate_sample_defaults(self) -> dict[str | None, ElementRequest]:
        """Validate that sample defaults are unique per sampleid."""
        sample_defaults: dict[str, ElementRequest] = {}
        for sample in self.sample:
            if sample.name is not None or sample.element_id is not None:
                continue
            #
            if sample.sampleid not in sample_defaults:
                sample_defaults[sample.sampleid] = sample
                continue
            #
            msg = (
                "Multiple sample requests found for sampleid "
                f"{sample.sampleid!r}: "
                f"{[sample_defaults[sample.sampleid], sample]}. "
                "Each sampleid should have only one request without any "
                "additional configuration. Please combine requests or ensure "
                "that unique configurations have unique name aliases assigned."
            )

            raise ValueError(msg)
        #
        sample_defaults.setdefault(None, ElementRequest())
        #
        return sample_defaults

    def _get_element_requests(
        self,
        sampleid: str | None,
        element_type: (
            DataElementType | str | Sequence[DataElementType | str] | None
        ),
    ) -> list[ElementRequest]:
        """Return element requests that apply to one sample and type filter."""
        return [
            element
            for element in self.element
            if DataElementType.is_type(
                element.element_type, element_type, none_as_all=False
            )
            and (element.sampleid is None or element.sampleid == sampleid)
        ]

    def _add_candidate(
        self,
        merged: ElementRequest,
        sample: ElementRequest,
        element: ElementRequest,
    ) -> None:
        """Add a candidate for a merged element/sample request."""
        sample_base = self.sample_base.get(
            merged.sampleid, QueryConfigNormalizer()
        )
        self._candidates[merged.sampleid].append(
            ElementCandidate(
                merged, sample, element, sample_base, self.base_config
            )
        )

    def _find_matching_element_request(
        self,
        sampleid: str | None,
        sample: ElementRequest,
        elements: list[ElementRequest],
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
            msg = (
                "Multiple element names match onto the same "
                f"samples {sample}: {sets}. Resolution order is ambiguous. "
                "Please combine requests or ensure that unique configurations "
                "have unique name aliases assigned."
            )
            raise ValueError(msg)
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
            if (
                sample.sampleid is not None and sample.sampleid != sampleid
            ) or (sample.name is sample.element_id is None):
                continue
            matches = self._find_matching_element_request(
                sampleid, sample, elements
            )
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
        remaining = [
            e for e in elements if (e.name, e.element_type) not in matches
        ]
        sample_defaults = self._sample_defaults.get(
            sampleid, self._sample_defaults[None]
        )
        #
        for element in remaining:
            merged = self.merge(element, sample_defaults, sampleid=sampleid)
            self._add_candidate(merged, sample_defaults, element)

    def _with_missing_type_defaults(
        self,
        sampleid: str | None,
        element_type: (
            DataElementType | str | Sequence[DataElementType | str] | None
        ),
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
            if not any(
                c.request.element_type == e
                for c in self.candidates.get(sampleid, [])
            )
        ]
        sample_defaults = self._sample_defaults.get(
            sampleid, self._sample_defaults[None]
        )
        #
        for etype in elements:
            element = ElementRequest(element_type=etype)
            merged = self.merge(sample_defaults, element, sampleid=sampleid)
            self._add_candidate(merged, sample_defaults, element)

    def requests_for_sample(
        self,
        sampleid: str | None,
        element_type: (
            DataElementType | str | Sequence[DataElementType | str] | None
        ) = None,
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
        element_type: (
            DataElementType | str | Sequence[DataElementType | str] | None
        ) = None,
    ) -> None:
        """Get merged request candidates for all samples.

        Args:
            element_type: Optional element type or types to filter the
                returned candidates. If ``None``, all candidates are returned.
        """
        self._candidates = defaultdict(list)
        for sampleid in self.samples:
            self.requests_for_sample(sampleid, element_type)

    def iter_candidates(self) -> Generator[tuple[str | None, ElementCandidate]]:
        """Iterate over all candidates across samples."""
        for sampleid, candidates in self.candidates.items():
            yield from ((sampleid, candidate) for candidate in candidates)

    def iter_resolution_keys(
        self,
    ) -> Generator[
        tuple[
            str | None,
            set[
                tuple[
                    DataElementType | None, str | None, str | None, str | None
                ]
            ],
        ]
    ]:
        """Iterate over all candidates across samples."""
        for sampleid, candidates in self.candidates.items():
            yield (
                sampleid,
                {
                    candidate.request.resolution_key
                    for candidate in candidates
                    if candidate.request.element_id is not None
                },
            )
