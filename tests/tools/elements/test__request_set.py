"""tests for tools.elements._request_set."""

import pytest

from sidus.tools.elements._elements import (
    DataElementType,
    ElementRequest,
)
from sidus.tools.elements._request_set import (
    ElementRequestSet,
    ResolvedCandidate,
)


class TestElementRequestSet:
    """Tests for request-set lifecycle helpers and merge behavior."""

    def test_should_parse_request_sets_input(
        self,
    ):
        """Extending request sets should merge sample_base, append requests."""
        first = ElementRequestSet(
            sample_base={"sampleA": {"foo": "one"}},
            sample=[ElementRequest(sampleid="sampleA")],
            element=[ElementRequest(element_type="images")],
            base_config={"scale": 1},
        )
        assert first.sample_base["sampleA"].base_config == {"foo": "one"}
        assert len(first.sample) == 1
        assert len(first.element) == 1
        assert first.base_config.base_config["scale"] == 1

    def test_should_return_none_samples_when_no_samples_are_requested(self):
        """Empty request sets should resolve in the ``None`` samples."""
        assert ElementRequestSet().samples == [None]


class TestElementRequestSetCandidates:
    """Tests for `ElementRequestSet` request candidate expansion."""

    def test_requests_for_element_type_none_returns_request_per_element_type(
        self,
    ):
        """A sample default expands to one request per element type."""
        request_set = ElementRequestSet()
        sample_request = ElementRequest(sampleid="sampleA")
        request_set.sample.append(sample_request)

        out = request_set.requests_for_sample("sampleA", None)

        assert len(out) == 5
        element_types = ["images", "labels", "shapes", "points", "tables"]
        expected = [
            ResolvedCandidate(
                ElementRequest(
                    element_type=element_type,
                    sampleid="sampleA",
                ),
                None,
                sample_request,
            )
            for element_type in element_types
        ]
        assert out == expected

    def test_requests_for_multiple_element_types(self):
        """Global element requests replicate into the sample scope."""
        request_set = ElementRequestSet()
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
        request_set.element.extend(elements)
        request_set.sample.append(sample)

        out = request_set.requests_for_sample("sampleA", None)

        assert len(out) == 5
        assert out[:2] == [
            ResolvedCandidate(
                ElementRequest(
                    name="cells",
                    element_id="cells",
                    element_type=DataElementType.SHAPES,
                    sampleid="sampleA",
                ),
                elements[0],
                sample,
            ),
            ResolvedCandidate(
                ElementRequest(
                    name="hires",
                    element_id="hires",
                    element_type=DataElementType.IMAGES,
                    sampleid="sampleA",
                ),
                elements[1],
                sample,
            ),
        ]

    def test_requests_for_sample_uses_sample_default_when_no_elements(self):
        """A default sample request is retained when no elements are given."""
        request_set = ElementRequestSet()
        sample = ElementRequest(kwargs={"foo": "sample"})
        request_set.sample.append(sample)

        out = request_set.requests_for_sample("sampleA", DataElementType.SHAPES)
        assert out == [
            ResolvedCandidate(
                ElementRequest(
                    sampleid="sampleA",
                    element_type=DataElementType.SHAPES,
                    kwargs={"foo": "sample"},
                ),
                None,
                sample,
            )
        ]

    # pylint: disable=protected-access
    def test_merge_requests_rejects_conflicting_sampleid(self):
        """Merged requests must match the active sample scope."""
        with pytest.raises(ValueError, match=r"requested sampleid"):
            ElementRequestSet._merge_candidate(
                sampleid="sampleA",
                name="cells",
                element=ElementRequest(name="cells", sampleid="sampleB"),
                sample=None,
            )
