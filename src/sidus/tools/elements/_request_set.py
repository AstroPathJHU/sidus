"""Containers for normalized element/sample resolution requests."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from sidus.tools.elements._elements import DataElementType, ElementRequest
from sidus.tools.elements._query_config import QueryConfigNormalizer


@dataclass(frozen=True)
class ResolvedCandidate:
    """Merged request ready for element-key lookup in one sample scope.

    Args:
        request: Merged request used for concrete element lookup.
        element: Original global element request that contributed to the merge,
            if any.
        sample: Original sample-scoped request or sample default that
            contributed to the merge, if any.
    """

    request: ElementRequest
    element: ElementRequest | None = None
    sample: ElementRequest | None = None


@dataclass
class ElementRequestSet:
    """Container for normalized sample and element resolution requests.

    Args:
        sample_base: Per-sample base configuration keyed by sample ID.
            Values are normalized to :class:`.QueryConfigNormalizer` during
            initialization.
        sample: Top-level sample-scope requests. Named sample requests can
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

    def __post_init__(self) -> None:
        """Normalize base config and sample base to QueryConfigNormalizer."""
        self.base_config = QueryConfigNormalizer.from_fields(self.base_config)
        for sampleid, config in self.sample_base.items():
            self.sample_base[sampleid] = QueryConfigNormalizer.from_fields(
                config
            )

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
            sample: Named sample-scoped request.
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
    def _merge_candidate(
        sampleid: str | None,
        name: str | None,
        element: ElementRequest | None,
        sample: ElementRequest | None,
    ) -> ElementRequest:
        """Merge matching element/sample requests into one lookup request."""
        if element is None and sample is None:
            raise RuntimeError("Expected at least one request.")
        base = element or ElementRequest(name=name)
        override = sample or ElementRequest(name=name)
        return base.merge(override, name=name, sampleid=sampleid)

    def _get_sample_requests(
        self, sampleid: str | None
    ) -> tuple[list[ElementRequest], ElementRequest | None]:
        """Return named sample requests and the optional default request."""
        samples = [s for s in self.sample if s.applies_to_sample(sampleid)]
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
        self,
        sampleid: str | None,
        element_type: list[DataElementType] | None,
    ) -> list[ElementRequest]:
        """Return element requests that apply to one sample and type filter."""
        elements = [e for e in self.element if e.applies_to_sample(sampleid)]
        if element_type is None:
            return elements
        return [e for e in elements if e.element_type in (None, *element_type)]

    def _find_matching_element_request(
        self,
        sampleid: str | None,
        sample: ElementRequest,
        element: list[ElementRequest],
    ) -> tuple[ElementRequest, ElementRequest | None]:
        """Find a compatible global request by name, then element id.

        This allows users to specify global requests that apply to samples by
        name without needing to know element ids, while still supporting
        element id-based matching for cases where names are not unique.
        """
        matches = [r for r in element if self._elements_match(r, sample, 1)]
        #
        if not matches:
            matches = [r for r in element if self._elements_match(r, sample, 2)]
        #
        if len(matches) > 1:
            msg = (
                "Multiple element names match onto the same "
                f"samples {sample}: {matches}. Resolution order is ambiguous. "
                "Please combine requests or ensure that unique configurations "
                "have unique name aliases assigned."
            )
            raise ValueError(msg)
        #
        element_match = next(iter(matches), None)
        #
        merged = self._merge_candidate(
            sampleid, sample.name, element_match, sample
        )
        return merged, element_match

    def _find_element_candidate(
        self,
        sampleid: str | None,
        sample_defaults: ElementRequest | None,
        element: ElementRequest,
        used_element_keys: set[tuple[str | None, DataElementType | None]],
    ) -> ResolvedCandidate | None:
        """Return a candidate for an unmerged global element request."""
        if (element.name, element.element_type) in used_element_keys:
            return None
        merged = element.merge(sample_defaults, sampleid=sampleid)
        return ResolvedCandidate(merged, element, sample_defaults)

    def _with_missing_type_defaults(
        self,
        sampleid: str | None,
        candidates: list[ResolvedCandidate],
        sample_defaults: ElementRequest | None,
        element_type: list[DataElementType] | None,
    ) -> list[ResolvedCandidate]:
        """Add default per-type candidates missing from the candidate list.

        This ensures untyped or sample-default requests can still resolve one
        candidate per active element type when no explicit element request for
        that type was supplied.
        """
        for etype in DataElementType:
            #
            if element_type is not None and etype not in element_type:
                continue
            #
            if not any(c.request.element_type == etype for c in candidates):
                merged = ElementRequest(element_type=etype, sampleid=sampleid)
                #
                if sample_defaults is not None:
                    merged = sample_defaults.merge(merged, sampleid=sampleid)
                #
                candidates.append(
                    ResolvedCandidate(merged, sample=sample_defaults)
                )
        #
        return candidates

    def requests_for_sample(
        self,
        sampleid: str | None,
        element_type: DataElementType | list[DataElementType] | None = None,
    ) -> list[ResolvedCandidate]:
        """Return merged request candidates for one sample scope.

        Candidate construction proceeds in three stages: named sample requests
        merge with compatible global element requests, remaining unmerged
        global element requests are added, and defaults are added for any
        active element types that still have no candidate.
        """
        element_type = DataElementType.normalize_to_list(element_type)
        named_samples, sample_defaults = self._get_sample_requests(sampleid)
        elements = self._get_element_requests(sampleid, element_type)
        #
        candidates: list[ResolvedCandidate] = []
        used_element_keys = set()
        # First merge sample requests with matching global requests by name
        # or element id.
        for named_sample in named_samples:
            merged, element_match = self._find_matching_element_request(
                sampleid, named_sample, elements
            )
            candidates.append(
                ResolvedCandidate(merged, element_match, named_sample)
            )
            if element_match is not None:
                used_element_keys.add(
                    (element_match.name, element_match.element_type)
                )
        # Then add remaining element requests that haven't been merged.
        for element in elements:
            candidate = self._find_element_candidate(
                sampleid, sample_defaults, element, used_element_keys
            )
            if candidate is not None:
                candidates.append(candidate)
        # Finally, add default candidates for any missing element types.
        return self._with_missing_type_defaults(
            sampleid, candidates, sample_defaults, element_type
        )
