"""Containers for normalized element/sample resolution requests."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Self

from sidus.shared.utils._utils import _merge_dicts
from sidus.tools.elements._elements import DataElementType, ElementRequest
from sidus.tools.elements._query_config import (
    QueryConfig,
    QueryConfigNormalizer,
    QueryConfigSet,
)


@dataclass(frozen=True)
class ElementCandidate:
    """Merged request ready for element-key lookup for one sample.

    Args:
        request: Merged request used for concrete element lookup.
        element: Original global element request that contributed to the merge,
            if any.
        sample: Original sample request or sample default that
            contributed to the merge, if any.
        sample_base: Per-sample base configuration for the candidate's sample
            ID. This config is attached to candidates for a sample; it is not a
            standalone request source.
        base_config: Resolver-level default configuration for the candidate's
            sample ID.
    """

    request: ElementRequest
    element: ElementRequest | None = None
    sample: ElementRequest | None = None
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
    def element_config(self) -> QueryConfigNormalizer:
        """Return request fields relevant to element-key lookup."""
        return (
            QueryConfigNormalizer()
            if self.element is None
            else self.element.kwargs
        )

    @property
    def sample_config(self) -> QueryConfigNormalizer:
        """Return request fields relevant to sample element-key lookup."""
        return (
            QueryConfigNormalizer()
            if self.sample is None
            else self.sample.kwargs
        )

    @property
    def config_key(self) -> tuple[DataElementType | None, str | None]:
        """Return a hashable key for element type and selector."""
        return (self.request.element_type, self.request.element_id)

    @property
    def candidate_configs(self) -> list[QueryConfigNormalizer]:
        """List of query configs from highest to lowest precedence."""
        return [
            self.sample_config,
            self.sample_base,
            self.element_config,
            self.base_config,
        ]

    @property
    def merged_config(self) -> dict[str, Any]:
        """Return a merged config for element resolution.

        Resolver defaults are merged first, then element request config,
        sample-base config, and sample request config. Later values override
        earlier values.
        """
        return _merge_dicts(
            self.base_config.base_config,
            self.element_config.base_config,
            self.sample_base.base_config,
            self.sample_config.base_config,
        )

    @property
    def column(self) -> list[QueryConfigNormalizer]:
        """List of column configs for element resolution."""
        return [c for c in self.candidate_configs if c.column]

    @property
    def groups(self) -> list[QueryConfigNormalizer]:
        """List of group configs for element resolution."""
        return [g for g in self.candidate_configs if g.groups]

    def resolve_query_config(
        self, name: str, element_id: str, data: Any
    ) -> None | QueryConfigSet:
        """Return the merged column config for a given element ID and table.

        Args:
            name: Name of the query config to resolve.
            element_id: Element ID to resolve column config for.
            data: Table data to resolve column config for.
        """
        configs: list[QueryConfigNormalizer] = getattr(self, name)
        #
        for config in configs:
            #
            queries: list[QueryConfigSet] = getattr(config, name)
            #
            valid_queries: list[QueryConfig] = [
                q
                for v in queries
                if v.is_table_valid(element_id, data)
                for q in v.queries
            ]
            #
            if valid_queries:
                return QueryConfigSet.parse(valid_queries)
        return None


@dataclass
class ElementRequestSet:
    """Container for normalized sample and element resolution requests.

    Args:
        sample_base: Per-sample base configuration keyed by sample ID.
            Values are normalized to :class:`.QueryConfigNormalizer` during
            initialization. These values store shared config for a sample and
            do not create requests by themselves.
        sample: Top-level sample requests. Named sample requests can
            merge with global element requests by name or element ID.
        element: Global and sample-bound element requests.
        base_config: Resolver-level default configuration, normalized to
            :class:`.QueryConfigNormalizer` during initialization.
    """

    sample_base: dict[str | None, Mapping[str, Any] | QueryConfigNormalizer] = (
        field(default_factory=dict)
    )
    sample: list[ElementRequest] = field(default_factory=list)
    element: list[ElementRequest] = field(default_factory=list)
    base_config: dict[str, Any] | QueryConfigNormalizer = field(
        default_factory=QueryConfigNormalizer
    )
    candidates: list[ElementCandidate] = field(default_factory=list)
    matched: set[tuple[str | None, DataElementType | None]] = field(
        default_factory=set
    )

    def __post_init__(self) -> None:
        """Normalize base config and sample base to QueryConfigNormalizer."""
        self.base_config = QueryConfigNormalizer.normalize(self.base_config)
        #
        for sampleid, config in self.sample_base.items():
            self.sample_base[sampleid] = QueryConfigNormalizer.normalize(config)

    @property
    def samples(self) -> list[str | None]:
        """Return deterministic samples implied by the request set."""
        samples = {r.sampleid for r in self.sample if r.sampleid is not None}
        samples.update(
            {r.sampleid for r in self.element if r.sampleid is not None}
        )
        if not samples:
            return [None]
        return sorted(samples)

    @staticmethod
    def _elements_match(
        element: ElementRequest, sample: ElementRequest, stage: int
    ) -> bool:
        """Return whether an element request can merge with a sample request.

        Args:
            element: Global or sample-bound element request.
            sample: Named sample request.
            stage: Match stage. Stage ``1`` compares request ``name`` values;
                stage ``2`` compares ``element_id`` values.
        """
        field_name = "name" if stage == 1 else "element_id"
        return (
            element.element_type is None
            or sample.element_type is None
            or element.element_type == sample.element_type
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

    def _reset_state(self) -> None:
        """Reset stateful request set attributes."""
        self.candidates = []
        self.matched = set()

    def _add_candidate(
        self,
        merged: ElementRequest,
        element: ElementRequest | None = None,
        sample: ElementRequest | None = None,
    ) -> None:
        """Add a candidate for a merged element/sample request."""
        sample_base = self.sample_base.get(
            merged.sampleid, QueryConfigNormalizer()
        )
        self.candidates.append(
            ElementCandidate(
                merged, element, sample, sample_base, self.base_config
            )
        )

    def _get_sample_requests(
        self, sampleid: str | None
    ) -> tuple[list[ElementRequest], ElementRequest | None]:
        """Return named sample requests and the optional default request."""
        samples = [
            sample
            for sample in self.sample
            if sample.sampleid is None
            or (sampleid is not None and str(sample.sampleid) == str(sampleid))
        ]
        named_sample = [
            s for s in samples if s.name is not None or s.element_id is not None
        ]
        sample_defaults = [
            s for s in samples if s.name is None and s.element_id is None
        ]
        #
        if len(sample_defaults) > 1:
            raise ValueError(
                f"Multiple sample-level default requests found for sample "
                f"{sampleid!r}: {sample_defaults}"
            )
        #
        sample_defaults = sample_defaults[0] if sample_defaults else None
        #
        return named_sample, sample_defaults

    def _get_element_requests(
        self, sampleid: str | None, element_type: list[DataElementType] | None
    ) -> list[ElementRequest]:
        """Return element requests that apply to one sample and type filter."""
        elements = [
            element
            for element in self.element
            if element.sampleid is None
            or (sampleid is not None and str(element.sampleid) == str(sampleid))
        ]
        element_type = DataElementType.parse(element_type)
        if element_type is None:
            return elements
        return [e for e in elements if e.element_type in (None, *element_type)]

    def _find_matching_element_request(
        self,
        sampleid: str | None,
        sample: ElementRequest,
        elements: list[ElementRequest],
    ) -> None:
        """Find a compatible global request by name, then element id.

        This allows users to specify global requests that apply to samples by
        name without needing to know element ids, while still supporting
        element id-based matching for cases where names are not unique.
        """
        sets = [r for r in elements if self._elements_match(r, sample, 1)]
        #
        if not sets:
            sets = [r for r in elements if self._elements_match(r, sample, 2)]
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
        element_match = next(iter(sets), None)
        #
        if element_match is not None:
            self.matched.add((element_match.name, element_match.element_type))
        #
        base = element_match or ElementRequest(name=sample.name)
        merged = self.merge(base, sample, name=sample.name, sampleid=sampleid)
        self._add_candidate(merged, element_match, sample)

    def _find_element_candidates(
        self,
        sampleid: str | None,
        sample_defaults: ElementRequest | None,
        elements: list[ElementRequest],
    ) -> None:
        """Return a candidate for an unmerged global element request."""
        remaining = [
            e for e in elements if (e.name, e.element_type) not in self.matched
        ]
        for element in remaining:
            merged = self.merge(element, sample_defaults, sampleid=sampleid)
            self._add_candidate(merged, element, sample_defaults)

    def _with_missing_type_defaults(
        self,
        sampleid: str | None,
        sample_defaults: ElementRequest | None,
        element_type: list[DataElementType] | None,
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
            if not any(c.request.element_type == e for c in self.candidates)
        ]
        #
        for etype in elements:
            #
            merged = ElementRequest(element_type=etype, sampleid=sampleid)
            #
            if sample_defaults is not None:
                merged = self.merge(sample_defaults, merged, sampleid=sampleid)
            #
            self._add_candidate(merged, sample=sample_defaults)

    def requests_for_sample(
        self,
        sampleid: str | None,
        element_type: DataElementType | list[DataElementType] | None = None,
    ) -> list[ElementCandidate]:
        """Get merged request candidates for one sample.

        Candidate construction proceeds in three stages: named sample requests
        merge with compatible global element requests, remaining unmerged
        global element requests are added, and defaults are added for any
        active element types that still have no candidate.
        """
        named_samples, sample_defaults = self._get_sample_requests(sampleid)
        elements = self._get_element_requests(sampleid, element_type)
        #
        self._reset_state()
        # First merge sample requests with matching element requests by name
        # or element id.
        for named_sample in named_samples:
            self._find_matching_element_request(
                sampleid, named_sample, elements
            )

        # Then add remaining element requests that haven't been merged.
        self._find_element_candidates(sampleid, sample_defaults, elements)
        # Finally, add default candidates for any missing element types.
        self._with_missing_type_defaults(
            sampleid, sample_defaults, element_type
        )
        #
        return self.candidates
