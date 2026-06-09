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

    def test_should_extend_request_sets_when_additional_requests_are_added(
        self,
    ):
        """Extending request sets should merge sample_base, append requests."""
        first = ElementRequestSet(
            sample_base={"sampleA": {"foo": "one"}},
            sample=[ElementRequest(sampleid="sampleA")],
            element=[ElementRequest(element_type="images")],
            base_config={"scale": 1},
        )
        second = ElementRequestSet(
            sample_base={"sampleA": {"foo": "two", "bar": "x"}},
            sample=[ElementRequest(sampleid="sampleB")],
            element=[ElementRequest(element_type="shapes")],
            base_config={"scale": 2, "bbox": (0, 1, 0, 1)},
        )

        first.extend(second)

        assert first.sample_base["sampleA"] == {"foo": "two", "bar": "x"}
        assert len(first.sample) == 2
        assert len(first.element) == 2
        assert first.base_config["scale"] == 2
        assert first.base_config["bbox"] == (0, 1, 0, 1)

    def test_should_return_none_sample_scope_when_no_samples_are_requested(
        self,
    ):
        """Empty request sets should resolve in the ``None`` sample scope."""
        assert ElementRequestSet().sample_scopes() == [None]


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
