"""Container for normalized element/sample resolution requests."""

from dataclasses import dataclass, field
from typing import Any, Self

import dask.dataframe as dd
from anndata import AnnData
from geopandas import GeoDataFrame
from spatialdata.models import get_model
from xarray import DataArray, DataTree

from sidus.shared._constants import SpatialDataCONST
from sidus.tools.elements._elements import (
    ALL_ELEMENT_TYPES,
    DataElementType,
    ElementRequest,
)


def _data_to_element_type(data: Any) -> DataElementType | None:
    """Return the element type for a direct spatial element object."""
    if isinstance(
        data, AnnData | DataArray | DataTree | dd.DataFrame | GeoDataFrame
    ):
        return DataElementType(
            SpatialDataCONST.MODEL_TO_ELEMENT_TYPE[get_model(data)]
        )
    return None


@dataclass(frozen=True)
class ResolvedCandidate:
    """Merged resolution candidate for one sample scope."""

    element_request: ElementRequest | None
    sample_request: ElementRequest | None
    request: ElementRequest


@dataclass
class ElementRequestSet:
    """Container for normalized sample and element resolution requests.

    Args:
        sample_base: Per-sample base configuration keyed by sample ID.
        sample_requests: Top-level sample-scope requests.
        element_requests: Global and sample-bound element requests.
        base_config: Resolver-level default configuration.
    """

    sample_base: dict[str | None, dict[str, Any]] = field(default_factory=dict)
    sample_requests: list[ElementRequest] = field(default_factory=list)
    element_requests: list[ElementRequest] = field(default_factory=list)
    base_config: dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def _request_key(
        request: ElementRequest,
    ) -> tuple[str | None, DataElementType | None]:
        return request.name, request.element_type

    @staticmethod
    def _element_types_match(
        element_request: ElementRequest,
        sample_request: ElementRequest,
    ) -> bool:
        """Check if requests are compatible based on element type."""
        element_type = element_request.element_type
        sample_type = sample_request.element_type
        return (
            element_type is None
            or sample_type is None
            or element_type == sample_type
        )

    @staticmethod
    def _merge_candidate(
        sampleid: str | None,
        name: str | None,
        element_request: ElementRequest | None,
        sample_request: ElementRequest | None,
    ) -> ElementRequest:
        """Merge matching element/sample requests into one selector."""
        if element_request is None and sample_request is None:
            raise RuntimeError("Expected at least one request.")
        base = element_request or ElementRequest(name=name)
        override = sample_request or ElementRequest(name=name)
        return base.merge(override, name=name, sampleid=sampleid)

    def _sample_requests_for_scope(
        self, sampleid: str | None
    ) -> list[ElementRequest]:
        """Return sample requests that apply to one sample scope."""
        return [
            s for s in self.sample_requests if s.applies_to_sample(sampleid)
        ]

    def _element_requests_for_scope(
        self,
        sampleid: str | None,
        element_type: DataElementType | None,
    ) -> list[ElementRequest]:
        """Return element requests that apply to one sample and type."""
        element_requests = [
            e for e in self.element_requests if e.applies_to_sample(sampleid)
        ]
        if element_type is None:
            return element_requests
        return [
            e
            for e in element_requests
            if e.element_type is None or e.element_type == element_type
        ]

    @staticmethod
    def _named_sample_requests(
        sample_requests: list[ElementRequest],
    ) -> list[ElementRequest]:
        """Return sample-scoped explicit element requests."""
        return [
            s
            for s in sample_requests
            if s.name is not None or s.element_id is not None
        ]

    @staticmethod
    def _sample_default_request(
        sampleid: str | None,
        sample_requests: list[ElementRequest],
    ) -> ElementRequest | None:
        """Return one sample default request or raise on ambiguity."""
        sample_defaults = [
            s
            for s in sample_requests
            if s.name is None and s.element_id is None
        ]
        if len(sample_defaults) > 1:
            raise ValueError(
                f"Multiple sample-level default requests found for sample "
                f"{sampleid!r}: {sample_defaults}"
            )
        return sample_defaults[0] if sample_defaults else None

    def _find_matching_global_request(
        self,
        sample_request: ElementRequest,
        element_requests: list[ElementRequest],
    ) -> ElementRequest | None:
        """Find a compatible global request by name, then element id."""
        matches = [
            request
            for request in element_requests
            if request.name == sample_request.name
            and self._element_types_match(request, sample_request)
        ]
        if not matches:
            matches = [
                request
                for request in element_requests
                if request.element_id == sample_request.element_id
                and self._element_types_match(request, sample_request)
            ]
        if len(matches) > 1:
            raise ValueError(
                "Multiple global element requests match sample request "
                f"{sample_request}: {matches}"
            )
        return next(iter(matches), None)

    def _with_missing_type_defaults(
        self,
        sampleid: str | None,
        candidates: list[ResolvedCandidate],
        sample_default: ElementRequest | None,
        element_type: DataElementType | None,
    ) -> list[ResolvedCandidate]:
        """Add default per-type candidates missing from the candidate list."""
        for etype in ALL_ELEMENT_TYPES:
            if element_type is not None and etype != element_type:
                continue
            if not any(c.request.element_type == etype for c in candidates):
                merged = ElementRequest(element_type=etype, sampleid=sampleid)
                if sample_default is not None:
                    merged = sample_default.merge(merged)
                candidates.append(
                    ResolvedCandidate(
                        element_request=None,
                        sample_request=sample_default,
                        request=merged,
                    )
                )
        return candidates

    def requests_for_sample(
        self,
        sampleid: str | None,
        element_type: DataElementType | None = None,
    ) -> list[Self]:
        """Return merged element/sample requests for one sample scope."""
        sample_requests = self._sample_requests_for_scope(sampleid)
        element_requests = self._element_requests_for_scope(
            sampleid, element_type
        )

        named_sample_requests = self._named_sample_requests(sample_requests)
        sample_default = self._sample_default_request(sampleid, sample_requests)

        candidates: list[ResolvedCandidate] = []
        used_element_keys: set[tuple[str | None, DataElementType | None]] = (
            set()
        )

        for sample_request in named_sample_requests:
            global_request = self._find_matching_global_request(
                sample_request, element_requests
            )
            merged = self._merge_candidate(
                sampleid=sampleid,
                name=sample_request.name,
                element_request=global_request,
                sample_request=sample_request,
            )
            candidates.append(
                ResolvedCandidate(global_request, sample_request, merged)
            )
            if global_request is not None:
                used_element_keys.add(self._request_key(global_request))

        for element_request in element_requests:
            if self._request_key(element_request) in used_element_keys:
                continue
            merged = element_request.merge(sample_default, sampleid=sampleid)
            candidates.append(
                ResolvedCandidate(
                    element_request=element_request,
                    sample_request=sample_default,
                    request=merged,
                )
            )

        return self._with_missing_type_defaults(
            sampleid=sampleid,
            candidates=candidates,
            sample_default=sample_default,
            element_type=element_type,
        )

    def extend(self, other: Self) -> None:
        """Merge another request set into this one.

        Later non-``None`` values override earlier values for shared config
        keys.
        """
        for sampleid, config in other.sample_base.items():
            out = dict(self.sample_base.get(sampleid, {}))
            out = {
                **out,
                **{
                    key: value
                    for key, value in config.items()
                    if value is not None
                },
            }
            self.sample_base[sampleid] = out

        self.sample_requests.extend(other.sample_requests)
        self.element_requests.extend(other.element_requests)

        for key, value in other.base_config.items():
            if value is not None:
                self.base_config[key] = value

    def copy(self) -> Self:
        """Return a shallow copy of this request set."""
        return ElementRequestSet(
            sample_base={k: dict(v) for k, v in self.sample_base.items()},
            sample_requests=list(self.sample_requests),
            element_requests=list(self.element_requests),
            base_config=dict(self.base_config),
        )

    def sample_scopes(self) -> list[str | None]:
        """Return deterministic sample scopes implied by the request set."""
        samples = {
            r.sampleid for r in self.sample_requests if r.sampleid is not None
        }
        samples.update(
            {
                r.sampleid
                for r in self.element_requests
                if r.sampleid is not None
            }
        )
        if not samples:
            return [None]
        return sorted(samples)
