"""Tests for base elements in the resolver module."""

import pytest

from sidus.shared.utils.sdata_utils import BBox
from sidus.tools.elements._elements import (
    DataElementType,
    ElementRequest,
    ElementRequestSet,
    ResolvedCandidate,
    SpatialContext,
    element,
    images,
    labels,
    points,
    shapes,
)

# pylint: disable=protected-access


class TestLayerHelpers:
    """Coverage for helper constructors returning ElementRequest objects."""

    def test_should_build_generic_layer_request_with_kwargs(self):
        """Layer helper should preserve selector fields and kwargs."""
        req = element(
            element_type=DataElementType.IMAGES,
            element_id="sampleid_test_hires_image",
            sampleid="pt15",
            name="main",
            alpha=0.5,
        )
        assert req.element_type == DataElementType.IMAGES
        assert req.element_id == "sampleid_test_hires_image"
        assert req.sampleid == "pt15"
        assert req.name == "main"
        assert req.kwargs["alpha"] == pytest.approx(0.5)

    @pytest.mark.parametrize(
        ("helper", "expected_type"),
        [
            (images, DataElementType.IMAGES),
            (shapes, DataElementType.SHAPES),
            (points, DataElementType.POINTS),
            (labels, DataElementType.LABELS),
        ],
    )
    def test_should_build_typed_layer_requests(self, helper, expected_type):
        """Typed helper wrappers should set the expected element type."""
        req = helper(element_id="x")
        assert req.element_type == expected_type


class TestElementRequestSet:
    """Tests for request-set lifecycle helpers and merge behavior."""

    def test_should_extend_request_sets_when_additional_requests_are_added(
        self,
    ):
        """Extending request sets should merge sample_base, append requests."""
        first = ElementRequestSet(
            sample_base={"sampleA": {"foo": "one"}},
            sample_requests=[ElementRequest(sampleid="sampleA")],
            element_requests=[ElementRequest(element_type="images")],
            base_config={"scale": 1},
        )
        second = ElementRequestSet(
            sample_base={"sampleA": {"foo": "two", "bar": "x"}},
            sample_requests=[ElementRequest(sampleid="sampleB")],
            element_requests=[ElementRequest(element_type="shapes")],
            base_config={"scale": 2, "bbox": (0, 1, 0, 1)},
        )

        first.extend(second)

        assert first.sample_base["sampleA"] == {"foo": "two", "bar": "x"}
        assert len(first.sample_requests) == 2
        assert len(first.element_requests) == 2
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
        request_set.sample_requests.append(sample_request)

        out = request_set.requests_for_sample("sampleA", None)

        assert len(out) == 5
        element_types = ["images", "labels", "shapes", "points", "tables"]
        expected = [
            ResolvedCandidate(
                None,
                sample_request,
                ElementRequest(
                    element_type=element_type,
                    sampleid="sampleA",
                ),
            )
            for element_type in element_types
        ]
        assert out == expected

    def test_requests_for_multiple_element_types(self):
        """Global element requests replicate into the sample scope."""
        request_set = ElementRequestSet()
        element_requests = [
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
        sample_request = ElementRequest(sampleid="sampleA")
        request_set.element_requests.extend(element_requests)
        request_set.sample_requests.append(sample_request)

        out = request_set.requests_for_sample("sampleA", None)

        assert len(out) == 5
        assert out[:2] == [
            ResolvedCandidate(
                element_requests[0],
                sample_request,
                ElementRequest(
                    name="cells",
                    element_id="cells",
                    element_type=DataElementType.SHAPES,
                    sampleid="sampleA",
                ),
            ),
            ResolvedCandidate(
                element_requests[1],
                sample_request,
                ElementRequest(
                    name="hires",
                    element_id="hires",
                    element_type=DataElementType.IMAGES,
                    sampleid="sampleA",
                ),
            ),
        ]

    def test_requests_for_sample_uses_sample_default_when_no_elements(self):
        """A default sample request is retained when no elements are given."""
        request_set = ElementRequestSet()
        sample_request = ElementRequest(kwargs={"foo": "sample"})
        request_set.sample_requests.append(sample_request)

        out = request_set.requests_for_sample("sampleA", DataElementType.SHAPES)

        assert out == [
            ResolvedCandidate(
                None,
                sample_request,
                ElementRequest(
                    sampleid="sampleA",
                    element_type=DataElementType.SHAPES,
                    kwargs={"foo": "sample"},
                ),
            )
        ]

    def test_merge_requests_rejects_conflicting_sampleid(self):
        """Merged requests must match the active sample scope."""
        with pytest.raises(ValueError, match=r"requested sampleid"):
            ElementRequestSet._merge_candidate(
                sampleid="sampleA",
                name="cells",
                element_request=ElementRequest(
                    name="cells", sampleid="sampleB"
                ),
                sample_request=None,
            )


class TestSpatialContext:
    """Tests for `SpatialContext` normalization and validation."""

    def test_create_spatial_context(self):
        """Spatial context is created and bbox is normalized."""
        context = SpatialContext(coordinate_system="test", bbox=[0, 0, 10, 10])
        assert context.coordinate_system == "test"
        assert context.bbox == BBox.from_input([0, 0, 10, 10])
