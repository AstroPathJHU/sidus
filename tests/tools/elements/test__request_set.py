"""Tests for tools.elements._request_set."""

import pytest

from sidus.tools.elements._elements import (
    DataElementType,
    ElementRequest,
)
from sidus.tools.elements._query_config import QueryConfigNormalizer
from sidus.tools.elements._request_set import (
    ElementCandidate,
    ElementRequestSet,
)


class TestElementRequestSet:
    """Tests for request-set lifecycle helpers and merge behavior."""

    def test_init_normalizes_config_mappings(self):
        """Request-set initialization normalizes base and sample configs."""
        first = ElementRequestSet(
            sample=[ElementRequest(sampleid="sampleA")],
            element=[ElementRequest(element_type="images")],
            sample_base={"sampleA": {"foo": "one"}},
            base_config={"scale": 1},
        )
        assert isinstance(first.sample_base["sampleA"], QueryConfigNormalizer)
        assert first.sample_base["sampleA"].base_config == {"foo": "one"}
        assert len(first.sample) == 1
        assert len(first.element) == 1
        assert first.base_config.base_config["scale"] == 1

    def test_samples_returns_none_when_no_samples_are_requested(self):
        """Empty request sets should resolve in the ``None`` samples."""
        assert ElementRequestSet().samples == (None,)

    def test_samples_returns_sorted_requested_sampleids(self):
        """Samples include sorted sample IDs from requests."""
        request_set = ElementRequestSet(
            sample=[ElementRequest(sampleid="b")],
            element=[ElementRequest(sampleid="a")],
        )

        assert request_set.samples == ("a", "b")

    def test_init_rejects_sample_base_without_request(self):
        """Sample-base configs must correspond to requested samples."""
        with pytest.raises(
            ValueError, match="must also correspond to a requested sample"
        ):
            ElementRequestSet(sample_base={"sampleA": {"foo": "one"}})


class TestElementRequestSetCandidates:
    """Tests for `ElementRequestSet` request candidate expansion."""

    def test_requests_for_element_type_none_returns_request_per_element_type(
        self,
    ):
        """A sample default expands to one request per element type."""
        sample = ElementRequest(sampleid="sampleA")
        request_set = ElementRequestSet([sample])
        request_set.requests_across_samples()
        candidates = [c for _, c in request_set.iter_candidates()]

        assert len(candidates) == 5
        element_types = ["images", "labels", "shapes", "points", "tables"]
        expected = [
            ElementCandidate(
                ElementRequest(element_type=element_type, sampleid="sampleA"),
                sample=sample,
                element=ElementRequest(element_type=element_type),
            )
            for element_type in element_types
        ]
        assert candidates == expected

    def test_requests_for_multiple_element_types(self):
        """Element requests replicate for the requested sample."""
        elements = [
            ElementRequest(
                name="cells",
                element_id="cells",
                element_type=DataElementType.SHAPES,
            ),
            ElementRequest(
                name="hires",
                element_id="hires",
                element_type=DataElementType.IMAGES,
            ),
        ]
        sample = ElementRequest(sampleid="sampleA")
        request_set = ElementRequestSet(sample=[sample], element=elements)
        request_set.requests_across_samples()
        candidates = [c for _, c in request_set.iter_candidates()]

        assert len(candidates) == 5
        assert candidates[:2] == [
            ElementCandidate(
                ElementRequest(
                    name="cells",
                    element_id="cells",
                    element_type=DataElementType.SHAPES,
                    sampleid="sampleA",
                ),
                sample=sample,
                element=elements[0],
            ),
            ElementCandidate(
                ElementRequest(
                    name="hires",
                    element_id="hires",
                    element_type=DataElementType.IMAGES,
                    sampleid="sampleA",
                ),
                sample=sample,
                element=elements[1],
            ),
        ]

    def test_requests_for_sample_uses_sample_default_when_no_elements(self):
        """A default sample request is retained when no elements are given."""
        request_set = ElementRequestSet(
            sample=[
                ElementRequest(sampleid="sampleA", kwargs={"foo": "sample"})
            ]
        )
        sample = request_set.sample[0]

        request_set.requests_across_samples(DataElementType.SHAPES)
        assert request_set.candidates["sampleA"][0].sample == sample

    def test_requests_for_sample_filters_to_active_element_type(self):
        """Active element type filters candidates and missing defaults."""
        request_set = ElementRequestSet(
            sample=[ElementRequest(sampleid="sampleA")],
            element=[
                ElementRequest(element_id="hires", element_type="images"),
                ElementRequest(element_id="cells", element_type="shapes"),
            ],
        )

        request_set.requests_across_samples(DataElementType.SHAPES)

        assert request_set.candidates["sampleA"] == [
            ElementCandidate(
                ElementRequest(
                    element_id="cells",
                    element_type=DataElementType.SHAPES,
                    sampleid="sampleA",
                ),
                sample=request_set.sample[0],
                element=request_set.element[1],
            ),
        ]

    def test_requests_for_sample_keeps_unmerged_elements(self):
        """Unmatched element requests remain as candidates."""
        request_set = ElementRequestSet(
            sample=[ElementRequest(name="cells", sampleid="sampleA")],
            element=[
                ElementRequest(
                    name="other",
                    element_id="other_shapes",
                    element_type="shapes",
                )
            ],
        )

        request_set.requests_across_samples(DataElementType.SHAPES)
        assert len(request_set.candidates["sampleA"]) == 2
        assert request_set.candidates["sampleA"][0] == ElementCandidate(
            ElementRequest(
                name="cells",
                sampleid="sampleA",
            ),
            sample=request_set.sample[0],
        )
        assert request_set.candidates["sampleA"][1] == ElementCandidate(
            ElementRequest(
                name="other",
                element_id="other_shapes",
                sampleid="sampleA",
                element_type=DataElementType.SHAPES,
            ),
            element=request_set.element[0],
        )

    def test_requests_for_sample_rejects_multiple_sample_defaults(self):
        """Only one default sample request may apply to a sample."""
        with pytest.raises(ValueError, match="Multiple sample"):
            ElementRequestSet(
                sample=[
                    ElementRequest(sampleid="sampleA", kwargs={"foo": 1}),
                    ElementRequest(sampleid="sampleA", kwargs={"bar": 2}),
                ]
            )

    def test_requests_for_sample_rejects_ambiguous_element_matches(self):
        """Named sample requests must not match multiple element requests."""
        request_set = ElementRequestSet(
            sample=[ElementRequest(name="cells", sampleid="sampleA")],
            element=[
                ElementRequest(
                    name="cells", element_id="a", element_type="shapes"
                ),
                ElementRequest(
                    name="cells", element_id="b", element_type="shapes"
                ),
            ],
        )

        with pytest.raises(ValueError, match="Resolution order is ambiguous"):
            request_set.requests_across_samples(DataElementType.SHAPES)
