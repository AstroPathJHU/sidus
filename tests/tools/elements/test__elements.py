"""
Tests for base elements in the resolver module.
"""

from anndata import AnnData
import numpy as np
import pytest

from sidus.tools.elements._elements import (
    DataElementType,
    ElementRequest,
    ElementRequestSet,
    SpatialContext,
    ResolvedCandidate,
    TargetConfig,
)
from sidus.tools.sdata_utils import BBox

# pylint: disable=protected-access


class TestTargetConfig:
    """Tests for `TargetConfig` normalization helpers."""

    def test_from_value_none(self):
        """None normalizes to a TargetConfig with vals=None."""
        config = TargetConfig.from_inputs(key="phenotype")
        assert isinstance(config, TargetConfig)
        assert config.vals is None

    def test_from_value_sequence(self):
        """Sequences normalize to a list stored in vals."""
        config = TargetConfig.from_inputs(key="phenotype", vals=["CD8", "Treg"])
        assert config.vals == ["CD8", "Treg"]

    def test_mapping_known_and_kwargs_keys(self):
        """Mappings populate known fields and store unknown keys in kwargs."""
        value = {
            "vals": ["CD8", "Treg"],
            "layer_name": "raw",
            "var_column": "phenotype",
            "table_name": "cell_table",
            "unknown": 123,
        }
        config = TargetConfig.from_inputs(key="phenotype", vals=value)
        #
        assert config.vals == ["CD8", "Treg"]
        assert config.layer_name == "raw"
        assert config.var_column == "phenotype"
        assert config.table_name == "cell_table"
        assert config.kwargs == {"unknown": 123}

    def test_input_fields_and_kwargs_keys(self):
        """Mappings populate known fields and store unknown keys in kwargs."""
        config = TargetConfig(
            key="phenotype",
            vals=["CD8", "Treg"],
            layer_name="raw",
            var_column="phenotype",
            table_name="cell_table",
            kwargs={"unknown": 123},
        )
        assert config.vals == ["CD8", "Treg"]
        assert config.layer_name == "raw"
        assert config.var_column == "phenotype"
        assert config.table_name == "cell_table"
        assert config.kwargs == {"unknown": 123}

    def test_mapping_allows_vals_in_key_field(self):
        """A mapping may provide vals under the target key itself."""
        value = {
            "phenotype": ["CD8", "Treg"],
            "layer_name": "raw",
        }
        config = TargetConfig.from_inputs(key="phenotype", vals=value)
        assert config.key == "phenotype"
        assert config.vals == ["CD8", "Treg"]
        assert config.layer_name == "raw"

    def test_mapping_vals_and_key_alias_must_match(self):
        """Conflicting vals via alias raises a clear error."""
        value = {"vals": ["CD8"], "phenotype": ["Treg"]}
        with pytest.raises(ValueError, match=r"received both"):
            TargetConfig.from_inputs(key="phenotype", vals=value)

        value = {"vals": ["CD8"], "phenotype": ["CD8"]}
        config = TargetConfig.from_inputs(key="phenotype", vals=value)
        assert config.vals == ["CD8"]

    def test_to_dict_drops_none_fields_and_keeps_kwargs(self):
        """to_dict omits None fields and merges in kwargs keys."""
        config = TargetConfig(key="phenotype", vals=None, kwargs={"x": 1})
        assert config.to_dict() == {"key": "phenotype", "x": 1}

        config = TargetConfig(
            key="phenotype", vals=["a"], layer_name="raw", kwargs={"x": 1}
        )
        out = config.to_dict()
        assert out["key"] == "phenotype"
        assert out["vals"] == ["a"]
        assert out["layer_name"] == "raw"
        assert out["x"] == 1

    def test_from_value_scalar(self):
        """Scalar target values are stored directly as vals."""
        config = TargetConfig.from_inputs(key="phenotype", vals=True)

        assert config.vals is True

    def test_str_includes_non_empty_fields(self):
        """String conversion includes visible TargetConfig fields."""
        config = TargetConfig.from_inputs(
            key="phenotype", vals={"vals": "CD8", "layer_name": "raw"}
        )

        out = str(config)

        assert "TargetConfig" in out
        assert "key='phenotype'" in out
        assert "vals='CD8'" in out

    def test_get_table_target_keys_resolves_obs_column(self):
        """get_table_target_keys resolves existing AnnData table columns."""
        table = AnnData(np.zeros((2, 1)))
        table.obs["phenotype"] = ["A", "B"]

        assert (
            TargetConfig(key="phenotype").get_table_target_keys("test", table)
            == "obs"
        )


class TestElementRequestSet:
    """Tests for request-set lifecycle helpers and merge behavior."""

    def test_should_extend_request_sets_when_additional_requests_are_added(
        self,
    ):
        """
        Extending request sets should merge sample_base and append requests.
        """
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
        expected = []
        for element_type in ("images", "labels", "shapes", "points", "tables"):
            expected.append(
                ResolvedCandidate(
                    None,
                    sample_request,
                    ElementRequest(
                        element_type=element_type,
                        sampleid="sampleA",
                    ),
                )
            )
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
